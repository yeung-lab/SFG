"""gedit_judge.py <items_en.jsonl> <data dir> <edited dir> <out jsonl> <summary json> [batch]: GEdit-Bench-EN VIEScore with
the official Step1X-Edit GEdit-Bench code (github stepfun-ai/Step1X-Edit @ 4cca05d, GEdit-Bench/viescore, unchanged and
imported as is): task 'tie', SC prompt = _context_no_delimit + _prompts_0shot_two_image_edit_rule + _prompts_0shot_tie_rule_SC
with <instruction>, PQ prompt = _context_no_delimit + _prompts_0shot_rule_PQ on the edited image only; both images resized
to 512*512 area as in run_gedit_score.process_single_item (source = input_image_raw); messages built by the official
Qwen25VL.prepare_prompt, decoded and parsed by its get_parsed_output settings (greedy, max_new_tokens 512) and
utils.mllm_output_to_dict; SC = min(SC scores), PQ = min(PQ scores), O = sqrt(SC*PQ); summary = calculate_statistics.py
(mean per task group, then mean over the 11 groups; also the intersection subset).
Two documented deviations: (1) judge = local Qwen2.5-VL-72B-Instruct bf16 (@89c86200) instead of the -AWQ fp16 checkpoint;
(2) throughput: B requests share one processor/generate call with left padding. A request whose batched output does not
parse is redone alone through the official get_parsed_output; if that still fails, mllm_output_to_dict(give_up_parsing=True)
as in VIEScore.evaluate's second try. Raw outputs are saved."""
import gc, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
import torch
from PIL import Image
OFF = Path(os.environ['GEDIT_DIR']).resolve()
sys.path.insert(0, str(OFF))
sys.path.insert(0, str(OFF / 'viescore'))  # as viescore/__init__.py does; mllm_tools is imported as a package
try:
    import megfile  # noqa: F401  (imported by the official qwen25vl_eval; unused on this path)
except ImportError:
    import types; sys.modules['megfile'] = types.ModuleType('megfile')
import vie_prompts
from utils import mllm_output_to_dict
from mllm_tools import qwen25vl_eval as qoff
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


def calculate_dimensions(target_area, ratio):  # verbatim from the official run_gedit_score.py
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    new_area = width * height
    return int(width), int(height), int(new_area)

GROUPS = ["background_change", "color_alter", "material_alter", "motion_change", "ps_human", "style_change", "subject-add",
          "subject-remove", "subject-replace", "text_change", "tone_transfer"]
SC_PROMPT = "\n".join([vie_prompts._context_no_delimit, vie_prompts._prompts_0shot_two_image_edit_rule, vie_prompts._prompts_0shot_tie_rule_SC])
PQ_PROMPT = "\n".join([vie_prompts._context_no_delimit, vie_prompts._prompts_0shot_rule_PQ])
WEIGHTS = os.environ['JUDGE_WEIGHTS']


class LocalQwen25VL(qoff.Qwen25VL):
    def __init__(self):  # official __init__ with the local bf16 checkpoint (no AWQ)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(WEIGHTS, torch_dtype=torch.bfloat16, device_map="auto").eval()
        self.processor = AutoProcessor.from_pretrained(WEIGHTS)


def batch_outputs(m, messages):
    qoff.set_seed(42)
    texts = [m.processor.apply_chat_template(x, tokenize=False, add_generation_prompt=True) for x in messages]
    image_inputs, video_inputs = process_vision_info(messages)
    m.processor.tokenizer.padding_side = 'left'
    inputs = m.processor(text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        gen = m.model.generate(**inputs, max_new_tokens=512, num_beams=1, do_sample=False, temperature=0.1, top_p=None)
    out = m.processor.batch_decode([o[len(i):] for i, o in zip(inputs.input_ids, gen)], skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)
    del inputs, gen; torch.cuda.empty_cache(); gc.collect()
    return out


def main():
    items = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
    data, edited, out_jsonl, summary = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
    B = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    done = {}
    if out_jsonl.exists():
        for x in open(out_jsonl):
            r = json.loads(x); done[r['idx']] = r
    todo = [it for it in items if it['idx'] not in done]
    assert all((edited / f"{it['idx']:05d}.png").exists() for it in items), 'missing edited images'
    m = LocalQwen25VL() if todo else None
    t0 = time.time()
    with open(out_jsonl, 'a') as fo:
        for k in range(0, len(todo), B):
            chunk = todo[k:k + B]
            reqs = []
            for it in chunk:
                src = Image.open(data / it['image']).convert('RGB')
                ed = Image.open(edited / f"{it['idx']:05d}.png").convert('RGB')
                sw, sh, _ = calculate_dimensions(512 * 512, src.width / src.height)
                ew, eh, _ = calculate_dimensions(512 * 512, ed.width / ed.height)
                src, ed = src.resize((int(sw), int(sh))), ed.resize((int(ew), int(eh)))
                reqs.append(m.prepare_prompt([src, ed], SC_PROMPT.replace("<instruction>", it['instruction'])))
                reqs.append(m.prepare_prompt(ed, PQ_PROMPT))
            try:
                raws = batch_outputs(m, reqs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); raws = [m.get_parsed_output(r) for r in reqs]
            for j, it in enumerate(chunk):
                res = {}
                for name, q, raw in (('SC', reqs[2 * j], raws[2 * j]), ('PQ', reqs[2 * j + 1], raws[2 * j + 1])):
                    allraw, d, mode = [raw], mllm_output_to_dict(raw, give_up_parsing=False), 'batched'
                    if d is False:
                        r2 = m.get_parsed_output(q); allraw.append(r2)
                        d, mode = mllm_output_to_dict(r2, give_up_parsing=False), 'single'
                        if d is False:
                            d, mode = mllm_output_to_dict(r2, give_up_parsing=True), 'give_up'
                    res[name] = dict(score=d['score'], mode=mode, raw=allraw)
                sc, pq = min(res['SC']['score']), min(res['PQ']['score'])
                rec = dict(idx=it['idx'], key=it['key'], task_type=it['task_type'], intersection_exist=it['intersection_exist'],
                           SC=sc, PQ=pq, O=math.sqrt(sc * pq), SC_scores=res['SC']['score'], PQ_scores=res['PQ']['score'],
                           SC_mode=res['SC']['mode'], PQ_mode=res['PQ']['mode'], SC_raw=res['SC']['raw'], PQ_raw=res['PQ']['raw'])
                fo.write(json.dumps(rec) + '\n'); fo.flush(); done[it['idx']] = rec
            print(f'judged {len(done)}/{len(items)} elapsed {time.time() - t0:.0f}s', flush=True)
    recs = [done[it['idx']] for it in items]
    def agg(rs):
        g = defaultdict(list)
        for r in rs: g[r['task_type']].append(r)
        per = {k: {m_: sum(r[m_] for r in g[k]) / len(g[k]) for m_ in ('SC', 'PQ', 'O')} | {'n': len(g[k])} for k in GROUPS if g[k]}
        return dict(avg={m_: sum(v[m_] for v in per.values()) / len(per) for m_ in ('SC', 'PQ', 'O')}, groups=per, n_groups=len(per),
                    n=len(rs), modes={md: sum(1 for r in rs for x in (r['SC_mode'], r['PQ_mode']) if x == md) for md in ('batched', 'single', 'give_up')})
    s = dict(fullset=agg(recs), intersection=agg([r for r in recs if r['intersection_exist']]))
    summary.write_text(json.dumps(s, indent=1))
    print('GEDIT_SCORE', json.dumps({k: {m_: round(v, 4) for m_, v in s[k]['avg'].items()} for k in s}), flush=True)


if __name__ == '__main__':
    main()
