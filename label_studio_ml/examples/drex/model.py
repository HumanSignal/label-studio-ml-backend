import os
import logging

from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Optional
from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse
from label_studio_ml.utils import DATA_UNDEFINED_NAME
from nace_sdk import NaceClient, RetryPolicy

logger = logging.getLogger(__name__)

VERSION = '0.1.0'
# Identifies this backend to Drex, so its requests are not counted as an unknown client
CLIENT = f'label-studio-drex/{VERSION}'

_client: Optional[NaceClient] = None


class DrexClassifier(LabelStudioMLBase):
    """Pre-annotates <Choices> over <Text> with Drex and sets each prediction's score to Drex's calibrated
    probability, so annotators can sort tasks by score and review only the uncertain ones."""

    NACE_API_KEY = os.getenv('NACE_API_KEY')
    DREX_MODEL = os.getenv('DREX_MODEL', 'drex-latest')
    DREX_INSTRUCTIONS = os.getenv('DREX_INSTRUCTIONS', 'Which label fits this text?')
    # Multi-label only: a label is predicted when Drex's probability for it is at least this
    DREX_THRESHOLD = float(os.getenv('DREX_THRESHOLD', 0.5))
    # Keep at or below your account's in-flight limit: https://console.nace.ai/docs/drex/reference/limits
    DREX_CONCURRENCY = int(os.getenv('DREX_CONCURRENCY', 8))

    def setup(self):
        self.set('model_version', f'{self.__class__.__name__}-v{VERSION}')
        if not self.NACE_API_KEY:
            logger.warning('NACE_API_KEY is not set, so every task will get no prediction')

    def get_client(self) -> NaceClient:
        global _client
        if _client is None:
            # Retries 429, 503 and 529 after the wait Drex asks for, so a large batch rides out rate limits
            _client = NaceClient(api_key=self.NACE_API_KEY, model=self.DREX_MODEL, client_info=CLIENT,
                                 retry=RetryPolicy(max_retries=5))
        return _client

    def get_label_studio_parameters(self) -> Dict:
        # Expects one <Choices> output over one <Text> input, like sklearn_text_classifier
        from_name, to_name, value = self.label_interface.get_first_tag_occurence('Choices', 'Text')
        tag = self.label_interface.get_control(from_name)
        # Drex sees each choice's visible value; results use its alias when one is set
        labels = {c.attr['value']: c.value for c in tag.labels_attrs.values()}
        hints = {c.attr['value']: c.attr.get('hint') for c in tag.labels_attrs.values()}
        return {
            'from_name': from_name,
            'to_name': to_name,
            'value': value,
            'labels': labels,
            'hints': hints,
            'multiple': tag.attr.get('choice') == 'multiple',
        }

    def _questions(self, config: Dict) -> Dict:
        if not config['multiple']:
            return {'label': {'type': 'choice', 'instructions': self.DREX_INSTRUCTIONS, 'criteria': config['hints']}}
        # Multi-label: one yes-or-no question per label, keyed by its position
        questions = {}
        for i, (label, hint) in enumerate(config['hints'].items()):
            question = {'type': 'noul', 'instructions': f'{self.DREX_INSTRUCTIONS}\nDoes the label "{label}" apply?'}
            if hint:
                question['criteria'] = {'true': hint}
            questions[f'l{i}'] = question
        return questions

    def _predict_one(self, text: str, config: Dict):
        try:
            answers = self.get_client().system_one(state=text, questions=self._questions(config)).answers
        except Exception as e:
            # One failed task gets no prediction instead of failing the whole batch
            logger.error(f'Drex request failed: {e}')
            return []
        if config['multiple']:
            p = [answers[f'l{i}'].noul for i in range(len(config['hints']))]
            chosen = [label for label, pi in zip(config['labels'], p) if pi >= self.DREX_THRESHOLD]
            # The prediction is only as sure as its least sure label decision
            score = min(max(pi, 1 - pi) for pi in p)
        else:
            answer = answers['label']
            chosen = [answer.choice]
            score = answer.probabilities[answer.choice]
        result = [{
            'from_name': config['from_name'],
            'to_name': config['to_name'],
            'type': 'choices',
            'value': {'choices': [config['labels'][label] for label in chosen]},
        }] if chosen else []
        return {'result': result, 'score': score, 'model_version': self.get('model_version')}

    def predict(self, tasks: List[Dict], context: Optional[Dict] = None, **kwargs) -> ModelResponse:
        config = self.get_label_studio_parameters()
        texts = []
        for task in tasks:
            value = task['data'].get(config['value']) or task['data'].get(DATA_UNDEFINED_NAME)
            texts.append(self.preload_task_data(task, value))
        with ThreadPoolExecutor(max_workers=self.DREX_CONCURRENCY) as pool:
            predictions = list(pool.map(lambda text: self._predict_one(text, config), texts))
        return ModelResponse(predictions=predictions, model_version=self.get('model_version'))
