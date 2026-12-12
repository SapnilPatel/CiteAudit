"""Frontier-LLM baseline: Claude Opus 5.5, prompted, on the same evidence as our classifier.

Answers the instructor's final-presentation feedback ("add a more frontier LLM baseline").
The prompt is the team's guideline prompt (IMPROVED_INSTRUCTIONS) from
github.com/sliuliu/citation-integrity, scripts/llm_threeclass.py, copied verbatim, so this run is
comparable with the gpt-oss-20b / Qwen / MedGemma runs there. It was fixed before this model saw
any citation; nothing is tuned on test. Evidence is our released reranker's top 20
(data_train/target/ours_20r*), the same premise our NLI classifier reads.

  python scripts/llm_frontier.py smoke --n 3          # 3 dev citations, synchronous
  python scripts/llm_frontier.py estimate             # token count and cost, dev + test
  python scripts/llm_frontier.py submit --split dev   # Message Batches API, 50% price
  python scripts/llm_frontier.py collect --split dev  # waits, then writes predictions
  python scripts/llm_frontier.py retry --split dev    # re-send refusals with server-side fallback
  python scripts/eval_frontier.py                      # metrics + paired tests

Credentials: `ant auth login` or ANTHROPIC_API_KEY.
"""
import argparse
import json
import time
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'classification' / 'frontier'
MODEL = 'claude-opus-5-5'
EFFORT = 'medium'
PRICE_IN, PRICE_OUT = 4.00, 20.00   # $ per 1M tokens, standard; batches are half
EVIDENCE = {'dev': ('ours_20r', 'claims_dev.jsonl'), 'test': ('ours_20r_test', 'claims_test.jsonl'),
            # train: the cross-validated reranker's evidence, the same premise behind our classifier's
            # out-of-fold predictions, so a combiner can be fitted by CV on train
            'train': ('ours_20r_train_cv', 'claims_train.jsonl')}
LABELS = ['ACCURATE', 'NOT_ACCURATE', 'IRRELEVANT']

# Verbatim from sliuliu/citation-integrity scripts/llm_threeclass.py (IMPROVED_INSTRUCTIONS).
INSTRUCTIONS = """You check whether a citation in a biomedical article faithfully reflects the paper it cites. You receive the citing text and excerpts retrieved from the cited paper. The excerpts are not the whole paper and may miss the relevant passage. The marker <|cit|> shows where the cited paper is referenced, <|multi_cit|> means it is cited together with other papers at that point, and <|other_cit|> refers to a different paper.

Assign one label, using the first category that applies:
- IRRELEVANT: the cited paper is about a different matter altogether, so the citation has nothing to do with its content.
- NOT_ACCURATE: the paper is relevant to the citation, but the citation has one of these errors:
  - CONTRADICT: it contradicts a statement in the paper.
  - NOT_SUBSTANTIATE: the paper fails to substantiate all statements made in the citing text. A citation with several claims is not substantiated if any of them is unsupported.
  - MISQUOTE: numbers or percentages are misquoted.
  - OVERSIMPLIFY: findings are oversimplified or overgeneralized, for example by dropping qualifications such as population, region or conditions.
  - ETIQUETTE: the citation is ambiguous and it is unclear what is being cited from this paper. This often occurs when it is one of several citations placed together after a statement covering more than this paper discusses.
- ACCURATE: the citing text is consistent with the paper. This includes paper statements that themselves report earlier work.

Do not give the citing authors the benefit of the doubt, and limit inference. Check each claim in the citing text separately against the excerpts. When a topic is discussed in the excerpts but a claim about it is not supported, that is NOT_SUBSTANTIATE rather than IRRELEVANT.

Reply with only a JSON object with exactly these keys: "explanation" (one sentence), "error_type" (one of "NONE", "CONTRADICT", "NOT_SUBSTANTIATE", "MISQUOTE", "OVERSIMPLIFY", "ETIQUETTE", "IRRELEVANT"), "accurate_score", "not_accurate_score", "irrelevant_score" (integers from 0 to 100 showing how strongly each label applies), and "label" ("ACCURATE", "NOT_ACCURATE" or "IRRELEVANT").

Examples, from the annotation guidelines:

Citing text: Patients receiving remdesivir had a shorter time to recovery (median time to recovery, 10 [95% CI, 9-11] vs 15 [95% CI, 13-18] days; rate ratio for recovery, 1.29 [95% CI, 1.12-1.49]) [<|cit|>].
Excerpt: Those who received remdesivir had a median recovery time of 10 days (95% confidence interval [CI], 9 to 11), as compared with 15 days (95% CI, 13 to 18) among those who received placebo (rate ratio for recovery, 1.29; 95% CI, 1.12 to 1.49).
Label: ACCURATE. The figures match.

Citing text: It is known that glycosylation has crucial roles in viral pathobiology, such as protein proper folding and viral tropism [<|cit|>].
Excerpt: Viral glycosylation has wide-ranging roles in viral pathobiology, including mediating protein folding and stability and shaping viral tropism (9).
Label: ACCURATE. The paper states this, although it reports earlier work.

Citing text: This is coherent with the fact that hACE2 expression were not observed in the gut of the mice used in that study [<|cit|>].
Excerpt: In the gastrointestinal tract of K18-hACE2 mice, hACE2 was expressed most abundantly in the colon, which correlated with infection seen at later time points.
Label: NOT_ACCURATE, CONTRADICT. The colon is part of the gut.

Citing text: Most studies have focused on the prevalence of high BMI, associating it with increased risk of conditions such as coronary heart disease, stroke, diabetes, and cancer [<|cit|>].
Excerpt: Metabolic mediators of the effects of body-mass index, overweight, and obesity on coronary heart disease and stroke: a pooled analysis of 97 prospective cohorts with 1.8 million participants.
Label: NOT_ACCURATE, NOT_SUBSTANTIATE. The paper does not examine the BMI-cancer association.

Citing text: Recent reviews show 32% loss to follow-up during this pre-treatment period despite eligibility for ART [<|cit|>].
Excerpt: The rate of early mortality and loss to follow-up, which itself portends mortality for many, averages 23% across the region.
Label: NOT_ACCURATE, MISQUOTE. 23% is misquoted as 32%.

Citing text: Combination antiretroviral therapy has changed HIV-1 infection from a life-threatening disease to a manageable chronic condition, and life expectancy of people living with HIV is approaching that of non-infected individuals [<|cit|>].
Excerpt: A 20-year-old HIV-positive adult on ART in the U.S. or Canada is expected to live into their early 70s, a life expectancy approaching that of the general population.
Label: NOT_ACCURATE, OVERSIMPLIFY. Age and region qualifications are discarded.

Citing text: The iSPNs are enriched in enkephalin and D2 type dopamine receptors, project exclusively to the GPe, and play a role in suppression of unwanted movements [<|multi_cit|>].
Excerpt: Only the role of iSPNs in suppressing unwanted movements is discussed.
Label: NOT_ACCURATE, ETIQUETTE. It is unclear which statements this paper is cited for.

Citing text: All analyses were performed using R software version 3.0.2 (library survival) and Stata 13.0 (College Station, TX) [<|cit|>].
Excerpt: Closing the Gap: Increases in Life Expectancy among Treated HIV-Positive Individuals in the United States and Canada.
Label: IRRELEVANT. The paper has nothing to do with this software; the authors likely cited the wrong reference."""

SCHEMA = {
    'type': 'object',
    'properties': {
        'explanation': {'type': 'string'},
        'error_type': {'type': 'string', 'enum': ['NONE', 'CONTRADICT', 'NOT_SUBSTANTIATE', 'MISQUOTE',
                                                  'OVERSIMPLIFY', 'ETIQUETTE', 'IRRELEVANT']},
        'accurate_score': {'type': 'integer'},
        'not_accurate_score': {'type': 'integer'},
        'irrelevant_score': {'type': 'integer'},
        'label': {'type': 'string', 'enum': LABELS},
    },
    'required': ['explanation', 'error_type', 'accurate_score', 'not_accurate_score', 'irrelevant_score', 'label'],
    'additionalProperties': False,
}


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_label(claim):
    labels = {e['label'] for es in claim['evidence'].values() for e in es}
    label = labels.pop() if labels else 'IRRELEVANT'
    return 'IRRELEVANT' if label == 'NOT ENOUGH INFO' else label


def cases(split):
    folder, claims_file = EVIDENCE[split]
    base = ROOT / 'data_train' / 'target' / folder
    docs = {d['doc_id']: d['abstract'] for d in read_jsonl(base / 'corpus.jsonl')}
    out = []
    for c in read_jsonl(base / claims_file):
        sentences = ' '.join(f'[{i}] {s}' for i, s in enumerate(docs[c['cited_doc_ids'][0]]))
        text = f"# Test Case\n<context>\n{c['claim']}\n</context>\n\n<evidence>\n{sentences}\n</evidence>"
        out.append({'id': c['id'], 'gold': gold_label(c), 'text': text})
    return out


def params(case_text):
    return {
        'model': MODEL,
        'max_tokens': 8000,
        'system': [{'type': 'text', 'text': INSTRUCTIONS, 'cache_control': {'type': 'ephemeral'}}],
        'messages': [{'role': 'user', 'content': case_text}],
        'output_config': {'effort': EFFORT, 'format': {'type': 'json_schema', 'schema': SCHEMA}},
    }


def parse(message):
    if message.stop_reason != 'end_turn':
        return {'error': f'stop_reason={message.stop_reason}'}
    text = next((b.text for b in message.content if b.type == 'text'), '')
    try:
        ans = json.loads(text)
    except json.JSONDecodeError:
        return {'error': 'bad json', 'raw': text[:500]}
    scores = {'ACCURATE': ans['accurate_score'], 'NOT_ACCURATE': ans['not_accurate_score'],
              'IRRELEVANT': ans['irrelevant_score']}
    return {'label': ans['label'], 'error_type': ans['error_type'], 'scores': scores,
            'explanation': ans['explanation']}


def usage_dict(u):
    return {'input_tokens': u.input_tokens, 'output_tokens': u.output_tokens,
            'cache_read_input_tokens': u.cache_read_input_tokens or 0,
            'cache_creation_input_tokens': u.cache_creation_input_tokens or 0}


def cmd_smoke(client, args):
    for c in cases('dev')[:args.n]:
        m = client.messages.create(**params(c['text']))
        print(c['id'], 'gold', c['gold'], '->', parse(m), usage_dict(m.usage))


def cmd_estimate(client, args):
    total_in, n = 0, 0
    for split in ('dev', 'test'):
        cs = cases(split)
        sample = cs[::max(1, len(cs) // 20)]
        toks = [client.messages.count_tokens(model=MODEL, system=params(c['text'])['system'],
                                             messages=params(c['text'])['messages']).input_tokens for c in sample]
        mean = sum(toks) / len(toks)
        print(f'{split}: {len(cs)} citations, mean input {mean:.0f} tokens (sample of {len(toks)})')
        total_in += mean * len(cs)
        n += len(cs)
    out_per = args.out_tokens
    cost = (total_in * PRICE_IN + n * out_per * PRICE_OUT) / 1e6 / 2
    print(f'total input ~{total_in / 1e6:.2f}M, output ~{n * out_per / 1e6:.2f}M at {out_per}/citation; '
          f'batch cost ~${cost:.2f} (no caching credit counted)')


def cmd_submit(client, args):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    cs = cases(args.split)
    batch = client.messages.batches.create(requests=[
        Request(custom_id=f"{args.split}-{c['id']}", params=MessageCreateParamsNonStreaming(**params(c['text'])))
        for c in cs])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'batch_{args.split}.json').write_text(json.dumps({'batch_id': batch.id, 'model': MODEL, 'effort': EFFORT,
                                                               'n': len(cs)}, indent=1))
    print(args.split, batch.id, batch.processing_status, len(cs), 'requests')


def cmd_collect(client, args):
    info = json.loads((OUT / f'batch_{args.split}.json').read_text())
    while True:
        b = client.messages.batches.retrieve(info['batch_id'])
        if b.processing_status == 'ended':
            break
        print(time.strftime('%H:%M:%S'), b.processing_status, b.request_counts)
        time.sleep(60)
    gold = {c['id']: c['gold'] for c in cases(args.split)}
    rows, usage = [], {'input_tokens': 0, 'output_tokens': 0, 'cache_read_input_tokens': 0,
                       'cache_creation_input_tokens': 0}
    for r in client.messages.batches.results(info['batch_id']):
        cid = int(r.custom_id.split('-', 1)[1])
        row = {'id': cid, 'gold': gold[cid]}
        if r.result.type == 'succeeded':
            row.update(parse(r.result.message))
            u = usage_dict(r.result.message.usage)
            row['usage'] = u
            for k in usage:
                usage[k] += u[k]
        else:
            row['error'] = r.result.type
        rows.append(row)
    rows.sort(key=lambda x: x['id'])
    with open(OUT / f'opus55_{args.split}.jsonl', 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    cost = (usage['input_tokens'] * PRICE_IN + usage['cache_creation_input_tokens'] * PRICE_IN * 1.25
            + usage['cache_read_input_tokens'] * PRICE_IN * 0.1 + usage['output_tokens'] * PRICE_OUT) / 1e6 / 2
    info.update({'usage': usage, 'approx_cost_usd': round(cost, 2),
                 'errors': sum('error' in r for r in rows)})
    (OUT / f'batch_{args.split}.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def cmd_retry(client, args):
    """Re-send citations Opus refused (safety classifier, stop_reason=refusal) with server-side fallback
    (fallbacks='default', not available in batches). Records which model answered."""
    path = OUT / f'opus55_{args.split}.jsonl'
    rows = read_jsonl(path)
    text = {c['id']: c['text'] for c in cases(args.split)}
    cost = 0.0
    for row in rows:
        if row.get('error') != 'stop_reason=refusal':
            continue
        m = client.beta.messages.create(betas=['server-side-fallback-2026-07-01'], fallbacks='default',
                                        **params(text[row['id']]))
        served = m.model
        row.pop('error', None)
        row['refused_by_opus'] = True
        row['served_by'] = served
        row.update(parse(m))
        u = usage_dict(m.usage)
        row['retry_usage'] = u
        cost += (u['input_tokens'] * PRICE_IN + u['cache_read_input_tokens'] * PRICE_IN * 0.1
                 + u['cache_creation_input_tokens'] * PRICE_IN * 1.25 + u['output_tokens'] * PRICE_OUT) / 1e6
        print(row['id'], served, row.get('label', row.get('error')))
    with open(path, 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    print(f'retry cost (upper bound, Opus prices) ~${cost:.2f}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('smoke'); s.add_argument('--n', type=int, default=3)
    e = sub.add_parser('estimate'); e.add_argument('--out-tokens', type=int, default=800)
    for name in ('submit', 'collect', 'retry'):
        x = sub.add_parser(name); x.add_argument('--split', choices=['dev', 'test', 'train'], required=True)
    args = p.parse_args()
    client = anthropic.Anthropic()
    {'smoke': cmd_smoke, 'estimate': cmd_estimate, 'submit': cmd_submit, 'collect': cmd_collect, 'retry': cmd_retry}[args.cmd](client, args)


if __name__ == '__main__':
    main()
