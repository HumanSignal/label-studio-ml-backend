"""
Tests for the Drex ML backend. Drex is replaced by a mock HTTP transport, so no API key is needed:

    pip install -r requirements-test.txt
    pytest
"""

import json
import functools
import httpx
import pytest
import unittest.mock as mock

import model
from model import DrexClassifier

SINGLE_CONFIG = '''
<View>
  <Text name="text" value="$text"/>
  <Choices name="sentiment" toName="text" choice="single">
    <Choice value="Positive" hint="The customer is happy"/>
    <Choice value="Negative" alias="neg"/>
    <Choice value="Neutral"/>
  </Choices>
</View>'''

MULTI_CONFIG = '''
<View>
  <Text name="text" value="$text"/>
  <Choices name="topic" toName="text" choice="multiple">
    <Choice value="Battery" hint="Battery life or charging"/>
    <Choice value="Shipping"/>
    <Choice value="Support"/>
  </Choices>
</View>'''


def choice_answer(choice, probabilities):
    return {'label': {'type': 'choice', 'choice': choice, 'confidence': probabilities[choice],
                      'probabilities': probabilities}}


@pytest.fixture
def client():
    from _wsgi import init_app
    app = init_app(model_class=DrexClassifier)
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


@pytest.fixture
def drex():
    """Answers each Drex request with the next queued reply and records the requests."""
    replies, requests = [], []

    def handler(request):
        requests.append(request)
        status, answers = replies.pop(0)
        return httpx.Response(status, json={'model': 'drex-max-v1.2', 'answers': answers,
                                            'usage': {'input_tokens': 100, 'output_tokens': 10}})

    sdk = functools.partial(model.NaceClient, transport=httpx.MockTransport(handler))
    with mock.patch.object(model, 'NaceClient', sdk), mock.patch.object(model, '_client', None), \
            mock.patch.object(DrexClassifier, 'NACE_API_KEY', 'nace_sk_test'):
        yield replies, requests


def predict(client, config, texts):
    request = {'tasks': [{'data': {'text': t}} for t in texts], 'label_config': config}
    response = client.post('/predict', data=json.dumps(request), content_type='application/json')
    assert response.status_code == 200
    return json.loads(response.data)['results']


def test_single_choice(client, drex):
    replies, requests = drex
    replies.append((200, choice_answer('Negative', {'Positive': 0.01, 'Negative': 0.98, 'Neutral': 0.01})))
    results = predict(client, SINGLE_CONFIG, ['The battery died in two hours.'])

    body = json.loads(requests[0].content)
    assert body['state'] == 'The battery died in two hours.'
    assert body['questions']['label']['type'] == 'choice'
    assert body['questions']['label']['criteria'] == {
        'Positive': 'The customer is happy', 'Negative': None, 'Neutral': None}
    # The result uses the alias, and the score is Drex's probability for the chosen label
    assert results[0]['result'][0]['value']['choices'] == ['neg']
    assert results[0]['score'] == 0.98
    assert results[0]['model_version'] == f'DrexClassifier-v{model.VERSION}'


def test_multiple_choice(client, drex):
    replies, requests = drex
    replies.append((200, {f'l{i}': {'type': 'noul', 'noul': p, 'confidence': max(p, 1 - p)}
                          for i, p in enumerate([0.99, 0.02, 0.7])}))
    results = predict(client, MULTI_CONFIG, ['The battery died and support never replied.'])

    questions = json.loads(requests[0].content)['questions']
    assert [q['type'] for q in questions.values()] == ['noul'] * 3
    assert questions['l0']['criteria'] == {'true': 'Battery life or charging'}
    assert results[0]['result'][0]['value']['choices'] == ['Battery', 'Support']
    # The score is the least sure label decision: Support at 0.7
    assert results[0]['score'] == pytest.approx(0.7)


def test_failed_task_gets_no_prediction(client, drex):
    replies, _ = drex
    replies += [(200, choice_answer('Positive', {'Positive': 0.9, 'Negative': 0.05, 'Neutral': 0.05})),
                (422, {})]
    with mock.patch.object(DrexClassifier, 'DREX_CONCURRENCY', 1):
        results = predict(client, SINGLE_CONFIG, ['Great!', 'Too long for Drex'])
    assert results[0]['result'][0]['value']['choices'] == ['Positive']
    assert results[1] == []


def test_client_header(client, drex):
    replies, requests = drex
    replies.append((200, choice_answer('Neutral', {'Positive': 0.2, 'Negative': 0.2, 'Neutral': 0.6})))
    predict(client, SINGLE_CONFIG, ['It arrived.'])
    assert requests[0].headers['X-Nace-Client'] == f'label-studio-drex/{model.VERSION}'
    assert f'label-studio-drex/{model.VERSION}' in requests[0].headers['User-Agent']


def test_docker_compose_passes_every_setting_model_reads():
    # Each NACE_/DREX_ setting model.py reads must reach the container, or the Docker path silently fails
    import os, re
    here = os.path.dirname(__file__)
    read = set(re.findall(r"os\.getenv\('((?:NACE|DREX)_\w+)'", open(os.path.join(here, 'model.py')).read()))
    passed = set(re.findall(r'^\s*- (\w+)=', open(os.path.join(here, 'docker-compose.yml')).read(), re.M))
    assert read and read <= passed, read - passed
