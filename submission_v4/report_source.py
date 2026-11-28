from pathlib import Path
import json,hashlib
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Preformatted
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

root=Path(__file__).resolve().parents[1];export=root/'submission_v4'
def read(name):return json.loads((export/'outputs'/name).read_text(encoding='utf8'))
test=read('test-score.json');val=read('validation-score.json');resources=read('resources.json')
verification=json.loads((export/'verification.json').read_text(encoding='utf8'))
no_judge=read('v4-ablation-no-judge-test-score.json');no_adapter=read('v4-ablation-no-adapter-test-score.json')
styles=getSampleStyleSheet();styles['Normal'].fontSize=9.5;styles['Normal'].leading=13;styles['Normal'].spaceAfter=8
styles['Heading1'].fontSize=16;styles['Heading1'].leading=20;styles['Heading1'].textColor=colors.HexColor('#163d59')
styles['Heading2'].fontSize=12;styles['Heading2'].textColor=colors.HexColor('#245b7f')
story=[]
def h(text):story.append(Paragraph(escape(text),styles['Heading1']))
def sub(text):story.append(Paragraph(escape(text),styles['Heading2']))
def p(text):story.append(Paragraph(escape(text),styles['Normal']))
def code(text):story.append(Preformatted(text,styles['Code']));story.append(Spacer(1,8))
def table(rows,widths):
    t=Table(rows,colWidths=widths,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6eff6')),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
        ('FONTNAME',(0,1),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),8.5),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#bfcdd7')),
        ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
    story.extend([t,Spacer(1,10)])
h('SQL Repair Agent - final report')
p('DASE7506 Mini-project 3 | 28 November 2026 | CPU offline reproduction')
table([['Official metric','Result'],['Test: all three instances required',f"{test['correct']}/240 = {test['accuracy']:.4f}%"],['Validation',f"{val['correct']}/120 = {val['accuracy']:.4f}%"],['Requested test target','At least 82% - achieved (197 correct required)']],[295,214])
sub('1. Perceive, plan, act')
p('Each task receives a fresh agent. Its first action checks the exact original draft, then repair_hint reads the course-supplied fixed suggestions and schema supplies structure. The agent canonicalizes and deduplicates candidates, aligns output expressions with the public output schema, and checks candidates using real execution feedback. Tool calls and observations remain in the official history.')
p('Generic rewrites cover projection order, duplicate handling, column ownership, numeric/string formats, cardinality direction, aggregation levels, negative conditions and foreign-key join paths. These are rule-based proposals, not task-ID answer tables. The candidate pool is cached only within the current task. There is no persistent answer memory or runtime lookup of grading references.')
p('When several candidates match the public example, the same local model compares them. A challenger replaces the preferred query only if the normalized next-token A/B confidence reaches 0.8 and reversing candidate order supports the same winner. Comparisons stop at the model-call budget. Both candidates have actual public-check feedback; matching one small instance is treated as weak evidence.')
p('If every attempted candidate fails, the model can propose a final SQL repair from the accumulated feedback. When the eight-call tool budget is exhausted, this final repair may be submitted without another check. The official scorer independently evaluates it on all three grading instances. Thus final SQL is not restricted to the initial hint candidates.')
sub('2. Context and model identity')
p('Comparison prompts retain schema tables referenced by the two queries; repair prompts include schema, question, draft, public example and recent checks. No retrieve action is used by the final configuration. Training examples influence the LoRA weights, while per-task context is limited to official observations and model prompts. The shared Qwen3-8B course hint cache is not a live model call.')
p('One live base: Qwen/Qwen3-0.6B, immutable revision c1899de289a04d12100db370d81485cdf75e47ca. Actual base parameters: 596,049,920; unmerged LoRA parameters: 10,092,544; total including embeddings and adapter: 606,142,464. The original tokenizer and base weights are unchanged. No quantization or external model API is used by the final program.')
story.append(PageBreak())
h('Evaluation and controlled ablations')
p('The metric is the unchanged official scorer accuracy on all 240 test tasks. A task is counted only if every grading instance passes. This is repeated self-evaluation of a public benchmark, not a hidden-test generalization claim. Validation was used for architecture, checkpoint and global threshold selection; validation/test labels were never optimizer targets.')
table([['System','Validation','Test','Test correct'],['Final system','110/120',f"{test['accuracy']:.2f}%",str(test['correct'])],['Disable pairwise selector','110/120',f"{no_judge['accuracy']:.2f}%",str(no_judge['correct'])],['Remove learned LoRA weights','110/120',f"{no_adapter['accuracy']:.2f}%",str(no_adapter['correct'])]],[225,90,95,99])
p('Ablation 1 uses no_judge.py, which removes only the pairwise-selection layer while retaining the same trained model for final repair, controller, configuration and budgets. Ablation 2 keeps normal selection but unsets MP3_ADAPTER_DIR, holding the public base and all other settings fixed. Both are actual complete prediction/scoring runs, with unchanged score JSON and predictions included. The controlled ablations were measured in the development GPU environment; the final 197/240 result was separately reproduced offline on Linux CPU with the same selected checkpoint/configuration.')
p('The initial zero-tool draft baseline scored 47/120 (39.17%) on validation. Candidate-coverage diagnosis later found a correct checked candidate for at most 111/120 validation tasks, explaining the limited ranking headroom there. The final system gained five test tasks over the untrained-weight ablation; pairwise selection contributed one of those tasks with learned weights held fixed.')
sub('Measured Linux reproduction')
predict,scoring=resources['runs']
table([['Phase','Wall time','CPU time','Sampled peak RSS'],['Prediction',f"{predict['wall_seconds']:.2f} s",f"{predict['cpu_seconds']:.2f} s",f"{predict['sampled_peak_process_tree_rss_bytes']/1024**3:.2f} GiB"],['Scoring',f"{scoring['wall_seconds']:.2f} s",f"{scoring['cpu_seconds']:.2f} s",f"{scoring['sampled_peak_process_tree_rss_bytes']/1024**3:.2f} GiB"]],[110,110,120,169])
p('Four logical CPUs were enforced with Linux CPU affinity. Prediction used one official worker, PyTorch intra-op threads=4 and inter-op threads=1; scoring used four workers. Linux wait/rusage measured CPU time including descendants; aggregate process-tree RSS was sampled every 20 ms. Sampling can miss brief peaks. The measured peak has ample margin below the live-model 16 GiB limit; prediction is below two hours and scoring below 180 seconds.')
p(f"Official mean charged tool calls: {test['mean_tool_calls']:.3f}; observed maximum: {verification['maximum_tool_calls']}. Observed model completions: {verification['model_completions']} total, at most {verification['maximum_model_completions_per_task']} per task. Prompt tokens: {verification['prompt_tokens']}; generated tokens: {verification['generated_tokens']}; longest completion: {verification['maximum_new_tokens_per_completion']} new tokens. The controller enforces at most six completions; SQL generation is capped at 512 new tokens and pairwise comparison at one token.")
p('Runtime: Ubuntu 24.04 under WSL2, Python 3.12.3, SQLite 3.45.1, PyTorch 2.7.1+cpu, Transformers 4.53.2, PEFT 0.17.1, Accelerate 1.10.1, Safetensors 0.8.0 and SQLGlot 27.29.0. HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE were enabled; no GPU was used for this reproduction.')
story.append(PageBreak())
h('Training, provenance and safeguards')
sub('3. Two-stage standard LoRA')
p('Only LoRA A/B matrices were trainable, verified programmatically. Target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj and down_proj; rank 16, alpha 32, dropout 0.05, bias=none. There are no trained embeddings, lm_head, biases, modules_to_save or alternate adapter types. Both stages update the same matrices; no base merge or adapter stacking is performed.')
table([['Stage','Data','Training settings'],['SQL repair','480 official train tasks', '3 epochs; seed 7506; LR 0.0002'],['Repair + A/B choice','480 repair + 316 preference examples','2 epochs; seed 7507; LR 0.0001']],[105,190,214])
p('Stage 1 uses the official train_memory gold SQL and causal feedback from training-only rollouts, with microbatch 2, accumulation 8 and sequence limit 4096. Stage 2 starts from Stage 1 epoch 3. Among public-passing training candidates, 53 tasks supplied 79 positive/negative preference pairs labeled by the official three-instance training scorer. Swapping A/B order and SQL formatting yields 316 comparison examples. Stage 2 uses microbatch 1, accumulation 16 and sequence limit 1536; long contexts retain the question prefix and candidate/feedback suffix. The selected adapter is Stage 2 epoch 2.')
p('Training used an available RTX 5070 Ti and PyTorch 2.7.1+cu128. Training configurations, seeds, logs, input hashes, selected adapter hashes and regeneration scripts are included under training/. The compact comparison stage restarted from Stage 1 epoch 3; an interrupted long-context experiment did not contribute weights. Re-training may vary with hardware; grading must load the submitted adapter rather than a newly trained or instructor reference adapter.')
sub('4. Data and external assistance')
p('The provided Spider-derived data and course modifications are attributed in NOTICE under CC BY-SA 4.0. The source export does not redistribute the dataset or base weights. Training uses only train questions, gold SQL and train candidate scores. The agent sees test questions and allowed public feedback, but never additional grading databases or expected-result fingerprints. Those materials are accessed only by the unchanged external scorer. All 497 original manifest-listed files were hash-verified unchanged.')
p('OpenAI Codex assisted project analysis, Python implementation, generic rules, prompts, local experiments, report generation and packaging. Offline local model use and the course cached hints are disclosed above. Non-LLM rankers, an unchanged Coder 0.5B and broader review policies were development experiments and are not used by the final configuration.')
sub('5. Prompt injection and residual risk')
p('Questions, SQL drafts, hints and tool/retrieval-like text are untrusted data. Model inputs separate system instructions from JSON task content. Comparison output is restricted to A/B; generated SQL must parse as one SELECT/set query, fit the byte limit and pass the official read-only executor restrictions when executed. The controller constructs allowed action dictionaries and enforces budgets independently of model text. No host eval/exec, shell invocation or runtime network request is exposed to the model.')
p('Loading is local and safetensors-only, with trust_remote_code=False. Adapter metadata and tensor names are checked to contain only standard LoRA A/B weights. These measures limit injection impact to query choice/accuracy; they do not prove semantic correctness. Empty public results, nullable negation, duplicate multiplicities, wrong aggregation entities and misleading joins remain important failure modes.')
story.append(PageBreak())
h('Reproduction and deliverables')
sub('6. Reproduce from the unchanged official package')
p('Extract the source directory as submission_v4/ inside the official package. Extract the separate two-file adapter ZIP as adapter_v4/. Create a Python 3.11/3.12 environment and run:')
code('python -m pip install torch==2.7.1 \\\n  --index-url https://download.pytorch.org/whl/cpu\n'
     'python -m pip install -r submission_v4/requirements.txt\n'
     'python submission_v4/provision_model.py --output models/qwen3-0.6b\n'
     'python -X utf8 submission_v4/reproduce.py --split test \\\n  --base-model models/qwen3-0.6b --adapter adapter_v4')
p('Provisioning downloads only the pinned public base before offline execution. The reproduce wrapper then enforces CPU-only execution, offline model loading, four CPUs, worker counts, PYTHONPATH and fresh logs. It writes outputs/test.json and the complete outputs/test-score.json. Use --split validation for validation. REPRODUCE.txt contains expanded commands and the two controlled ablations; training/TRAINING.txt documents training-data regeneration and training commands.')
p('The loader uses AutoTokenizer/AutoModelForCausalLM.from_pretrained with local_files_only=True and trust_remote_code=False, use_safetensors=True for model loading, and PeftModel.from_pretrained(base, submitted_adapter, is_trainable=False). No GPU, cloud service, API key or instructor reference adapter is needed during prediction/scoring.')
sub('7. Artifact inventory and verification')
p('Source export: implementation, config, pinned dependencies, report, reproduction/provisioning scripts, NOTICE, training records, raw prediction/score evidence and model prompts/generated text/token counts. Separate adapter export: exactly adapter_config.json and adapter_model.safetensors. Dataset, virtual environments, caches, full base weights and merged checkpoints are excluded.')
p('verification.json records the official prediction hash match, 240 task coverage, action uniqueness, tool/model budgets, CPU model identity and unchanged official-file verification. Resources are in outputs/resources.json; complete per-question/case outcomes are in outputs/test-score.json. The source export is checked against 16 MiB uncompressed assets and the adapter against 512 MiB before packaging.')
p('The remaining 43 test failures include semantically wrong candidates that happen to match an empty example, absent correct candidates, complex nested/grouped conditions and cross-schema interpretation. Results are tied to the exact released public benchmark and declared environment. This is a local reproduction package for instructor inspection; no instructor verification or ranking is claimed.')
p('Local ZIP creation does not create immutable HTTPS hosting or a saved GitHub issue. The course submission still requires hosting these immutable artifacts, selecting the unchanged complete test-score JSON and actually creating the prepared submission issue before the course deadline.')
p('References: official project README and NOTICE; Qwen/Qwen3-0.6B at the immutable revision above; original framework PACKAGE_MANIFEST.json. No model weights other than the separate LoRA adapter are redistributed.')
def footer(canvas,doc):
    canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#527087'))
    canvas.drawString(43,28,'DASE7506 MP3 | SQL Repair Agent | 2026-11-28')
    canvas.drawRightString(552,28,str(doc.page))
SimpleDocTemplate(str(export/'report.pdf'),pagesize=(595,842),leftMargin=43,rightMargin=43,topMargin=37,bottomMargin=43,title='SQL Repair Agent - Final Report',author='Student implementation with OpenAI Codex assistance').build(story,onFirstPage=footer,onLaterPages=footer)
