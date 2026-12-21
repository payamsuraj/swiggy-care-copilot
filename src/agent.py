"""Rule-based customer support agent with grounded responses."""
import re
from src.memory import Memory
from src.text import classify_ticket
from src.tools import TOOLS, validate_order_id
from src.llm import build_prompt, mock_llm, MIN_SCORE

RULES = {
    'invalid': 'Reject malformed IDs before calling tools.',
    'order': 'Look up order; calculate compensation; optionally assess risk.',
    'memory': 'Use remembered facts or earlier user messages.',
    'policy': 'Retrieve policy evidence and apply similarity threshold.',
}


def run_agent(message, session):
    """Return answer and auditable tool trace for a Memory session."""
    if not isinstance(session, Memory):
        raise TypeError('session must be a Memory instance')
    trace = []
    if not isinstance(message, str) or not message.strip():
        return {'answer': 'Please enter a customer support question.', 'trace': trace}
    message = message.strip()
    q = message.lower()
    ids = re.findall(r'\bORD[0-9A-Za-z]*\b', message, re.I)
    # Do not mistake ordinary words such as order or orders for IDs.
    ids = [x.upper() for x in ids if x.lower() not in ('order', 'orders', 'ordered', 'ordering', 'ordinary')]
    if any(not validate_order_id(x) for x in ids):
        response = 'Invalid order ID. Use ORD followed by six digits.'
        session.add_turn(message, response)
        return {'answer': response, 'trace': trace}
    session.add_user(message)
    history = session.get_context(message)
    classification = classify_ticket(message)
    def call(name, value, rationale):
        result = TOOLS[name](value)
        trace.append({'thought': rationale, 'action': name,
                      'action_input': {'query' if name == 'search_policy' else 'order_id': value},
                      'observation': result})
        return result
    def grounded(text, source='MEMORY'):
        return mock_llm(build_prompt(message, [{'policy_id': source, 'text': text}], history))
    remembered = session.get_fact('last_order_id')
    followup = bool(re.search(r'\b(late|delay|compensation|wait|waiting)\b', q))
    order_id = ids[0] if ids else remembered if followup else None
    if 'what did i ask' in q or 'what did i say' in q:
        recalled = history['recalled']
        if recalled:
            item = recalled[0]
            response = grounded(f"Earlier, in turn {item['turn']}, you asked: {item['text']}")
        else:
            response = grounded('No earlier message is available.')
    elif 'my name' in q and ('what' in q or 'remind' in q):
        response = grounded(f"Your name is {session.get_fact('name', 'not known')}. Your remembered order is {remembered or 'not known'}.")
    elif order_id:
        details = call('get_order_details', order_id, 'Validate and retrieve the referenced order.')
        if not details['success']:
            response = details['message']
        else:
            comp = call('check_delay_compensation', order_id, 'Apply P01 to verified delivery delay.')
            if not comp['success']:
                response = comp['message']
            else:
                evidence = (f"Order {order_id}: promised {details['promised_eta_min']} minutes, "
                            f"actual {details['actual_delivery_min']} minutes. Delay: {comp['delay_min']} minutes. "
                            f"Eligible compensation: INR {comp['compensation_inr']}.")
                if 'risk' in q:
                    risk = call('predict_refund_risk', order_id, 'Requested risk assessment for human review.')
                    if risk['success']:
                        evidence += f" Estimated refund risk: {risk['refund_probability']:.1%}. Human review is required."
                response = grounded(evidence, 'P01')
    elif re.search(r'\b(?:i am|my name is|i\'m)\b', q) and session.get_fact('name') and not '?' in message:
        response = grounded(f"Hello {session.get_fact('name')}. How can I help with your order today?")
    else:
        result = call('search_policy', message, 'Retrieve relevant support policy.')
        chunks = result.get('results', [])
        if chunks and chunks[0]['score'] >= MIN_SCORE:
            response = mock_llm(build_prompt(message, chunks, history))
        else:
            response = mock_llm(build_prompt(message, [], history))
    session.add_ai(response)
    return {'answer': response, 'trace': trace, 'classification': classification,
            'memory': {'buffer_words': session.buffer_size(), 'dropped_turns': session.dropped_turns,
                       'facts': dict(session.facts), 'recalled': history['recalled']}}


def run_agent_tests():
    from pathlib import Path
    import json
    cases = [
        ('ORD000266 delivered so late what do I get?', 100),
        ('ORD000047 arrived late', 50),
        ('ORD000009 reached after long wait', 50),
        ('ORD000001 bit late', 0),
        ('ORD000002 fine just checking status', 0),
        ('ORD999999 never reached me', None),
        ('Where is ORD00026?', None),
        ('How long does a card refund take?', None),
    ]
    rows = ['# Agent report', '', '## Decision rules', '', *[f'- {v}' for v in RULES.values()], '', '## Eight fresh-session scenarios', '']
    for i, (query, amount) in enumerate(cases):
        r = run_agent(query, Memory())
        actions = [x['action'] for x in r['trace']]
        if amount is not None:
            assert actions[:2] == ['get_order_details', 'check_delay_compensation']
            assert r['trace'][1]['observation']['compensation_inr'] == amount
            assert r['answer'].endswith('[P01]')
        elif i == 5:
            assert actions == ['get_order_details'] and 'not found' in r['answer']
        elif i == 6:
            assert not actions and 'Invalid' in r['answer']
        else:
            assert actions == ['search_policy'] and r['answer'].endswith('[P02]')
        print('PASS:', query, '|', r['answer'])
        rows.extend([f'### Scenario {i+1}: {query}', '', '```json', json.dumps(r, indent=2, ensure_ascii=False), '```', ''])
    turns = [
        'Hi, I am Aarav from Pune.',
        'My order ORD000266 was very late.',
        'Will I get any compensation for it?',
        'Also what is the refund timeline for UPI?',
        'Can I use two promo codes next time?',
        'How do I change my registered mobile number?',
        'Do Gold members get free delivery?',
        'The app freezes on the cart page.',
        'What is the cancellation fee after the restaurant accepts?',
        'Is Cash on Delivery allowed for a 2500 rupee order?',
        'Remind me which order I complained about and what is my name?',
        'What did I ask earlier about changing my number?',
    ]
    session = Memory()
    rows.extend(['## Twelve-turn conversation', ''])
    for i, query in enumerate(turns, 1):
        r = run_agent(query, session)
        assert session.buffer_size() <= 150
        if i == 3:
            assert 'ORD000266' in r['answer'] and 'INR 100' in r['answer']
        if i == 11:
            assert 'Aarav' in r['answer'] and 'ORD000266' in r['answer'] and session.dropped_turns > 0
        if i == 12:
            assert any(x['turn'] == 6 for x in r['memory']['recalled'])
            assert 'mobile number' in r['answer'].lower()
        print(f'Turn {i}:', r['answer'], '| Buffer:', session.buffer_size(), '| Dropped:', session.dropped_turns)
        rows.extend([f'### Turn {i}: {query}', '', '```json', json.dumps(r, indent=2, ensure_ascii=False), '```', ''])
    assert not run_agent('', Memory())['trace']
    rows.extend(['## Single versus multiple agents', '', 'A single agent keeps routing deterministic.', 'It shares one session memory across tools.', 'It is easier to test and debug locally.', 'Multiple agents could specialize in payments and delivery.', 'They would need coordination and shared state.', 'That adds latency and possible inconsistent decisions.', 'This prototype therefore uses one rule-based agent.', 'Production deployment would require authentication and human oversight.'])
    path = Path(__file__).resolve().parents[1] / 'docs' / 'agent_report.md'
    path.write_text('\n'.join(rows)+'\n', encoding='utf-8')
    print('All agent validation checks passed. Report:', path)


if __name__ == '__main__':
    run_agent_tests()
