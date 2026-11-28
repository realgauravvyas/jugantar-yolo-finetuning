"""Train and evaluate a small GLM-OCR LoRA using local Jugantar crops."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time
import unicodedata

from PIL import Image
from peft import LoraConfig, get_peft_model
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, GlmOcrForConditionalGeneration


PROMPT = 'Text Recognition:'
SEED = 1946


def read_rows(folder, split):
    with (folder / f'{split}.jsonl').open(encoding='utf-8') as source:
        return [json.loads(line) for line in source]


def encode_crop(processor, folder, row, prompt=PROMPT):
    with Image.open(folder / row['crop']) as file:
        image = file.convert('RGB')
    message = [{'role': 'user', 'content': [{'type': 'image', 'image': image},
                                             {'type': 'text', 'text': prompt}]}]
    template_settings = {'enable_thinking': False} if prompt == PROMPT else {}
    return processor.apply_chat_template(message, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors='pt', **template_settings)


def move(inputs):
    return {key: tensor.to('cuda', dtype=torch.bfloat16) if tensor.is_floating_point() else tensor.to('cuda')
            for key, tensor in inputs.items()}


def train_input(processor, folder, row, eos, encode):
    fields = encode(processor, folder, row)
    target = processor.tokenizer(row['text'], add_special_tokens=False, return_tensors='pt').input_ids
    target = torch.cat([target, target.new_tensor([[eos]])], dim=1)
    prompt_ids = fields['input_ids']
    fields['input_ids'] = torch.cat([prompt_ids, target], dim=1)
    fields['attention_mask'] = torch.cat([fields['attention_mask'], torch.ones_like(target)], dim=1)
    if 'mm_token_type_ids' in fields:
        fields['mm_token_type_ids'] = torch.cat([fields['mm_token_type_ids'], torch.zeros_like(target)], dim=1)
    fields['labels'] = torch.cat([torch.full_like(prompt_ids, -100), target], dim=1)
    return move(fields)


def edit_distance(reference, prediction):
    current = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, 1):
        previous, current = current, [i]
        for j, actual in enumerate(prediction, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (expected != actual)))
    return current[-1]


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


@torch.inference_mode()
def evaluate(model, processor, folder, rows, name, encode=encode_crop):
    model.eval()
    totals = defaultdict(lambda: {'char_errors': 0, 'chars': 0, 'word_errors': 0, 'words': 0})
    exact = capped = 0
    started = time.perf_counter()
    for idx, row in enumerate(rows, 1):
        fields = move(encode(processor, folder, row))
        result = model.generate(**fields, max_new_tokens=192, do_sample=False, use_cache=True)
        tail = result[0, fields['input_ids'].shape[1]:]
        guess = normalize(processor.decode(tail, skip_special_tokens=True))
        correct = normalize(row['text'])
        counts = totals[row['issue']]
        counts['char_errors'] += edit_distance(correct, guess)
        counts['chars'] += len(correct)
        counts['word_errors'] += edit_distance(correct.split(), guess.split())
        counts['words'] += len(correct.split())
        exact += guess == correct
        capped += len(tail) == 192
        if idx == 1 or idx % 12 == 0:
            print(f'{name} scoring {idx}/{len(rows)}', flush=True)
    stats = {key: sum(row[key] for row in totals.values()) for key in ('char_errors', 'chars', 'word_errors', 'words')}
    return {'pairs': len(rows), 'issues': len(totals), 'seconds': time.perf_counter() - started,
            'cer': stats['char_errors'] / stats['chars'], 'wer': stats['word_errors'] / stats['words'],
            'exact_matches': exact, 'generation_caps_reached': capped, 'counts_by_issue': dict(totals)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--paddle-baseline', type=Path, help='Use PaddleOCR-VL with its already measured validation baseline')
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.manual_seed(SEED)
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    model_class = AutoModelForImageTextToText if args.paddle_baseline else GlmOcrForConditionalGeneration
    base = model_class.from_pretrained(args.base, local_files_only=True,
                                       dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    if args.paddle_baseline:
        def encode(processor, folder, row):
            return encode_crop(processor, folder, row, prompt='OCR:')
    else:
        encode = encode_crop
    modules = [name for name, layer in base.named_modules() if isinstance(layer, torch.nn.Linear)
               and '.language_model.' in name and name.endswith(('.q_proj', '.v_proj'))]
    if not modules:
        raise RuntimeError('No language attention modules were found for LoRA')
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=modules))
    model.print_trainable_parameters()
    training = read_rows(args.data, 'train')
    validation = read_rows(args.data, 'val')
    if {row['issue'] for row in training} & {row['issue'] for row in validation}:
        raise RuntimeError('Training and validation issues overlap')
    random.Random(SEED).shuffle(training)
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
    accum = 4
    ending_tokens = model.generation_config.eos_token_id
    eos = ending_tokens[0] if isinstance(ending_tokens, list) else ending_tokens
    start = time.perf_counter()
    losses = []
    print(f'Starting LoRA training on {len(training)} crops, {len(modules)} attention projections', flush=True)
    for idx, row in enumerate(training, 1):
        loss = model(**train_input(processor, args.data, row, eos, encode), use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at crop {idx}')
        group_size = min(accum, len(training) - ((idx - 1) // accum) * accum)
        (loss / group_size).backward()
        losses.append(loss.detach().item())
        if idx % accum == 0 or idx == len(training):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if idx == 1 or idx % 16 == 0:
            print(f'train {idx}/{len(training)} loss_recent={sum(losses[-16:]) / len(losses[-16:]):.4f} '
                  f'elapsed={time.perf_counter() - start:.1f}s GPU_peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB', flush=True)
    train_seconds = time.perf_counter() - start
    peak_memory = torch.cuda.max_memory_allocated() / 2**30
    adapter = args.output / 'adapter'
    model.save_pretrained(adapter)
    print(f'Adapter saved after {train_seconds:.1f} seconds', flush=True)
    if args.paddle_baseline:
        original = json.loads(args.paddle_baseline.read_text(encoding='utf-8'))
        if original['pairs'] != len(validation) or set(original['counts_by_issue']) != {row['issue'] for row in validation}:
            raise RuntimeError('The baseline and comparison validation sets differ')
    else:
        with model.disable_adapter():
            original = evaluate(model, processor, args.data, validation, 'released', encode=encode)
    adapted = evaluate(model, processor, args.data, validation, 'adapted', encode=encode)
    report = {'data_reference': 'Existing text on validation issues. No independent human transcription.',
              'train_pairs': len(training), 'train_seconds': train_seconds, 'train_loss': sum(losses) / len(losses),
              'train_cuda_peak_gib': peak_memory, 'learning_rate': args.learning_rate,
              'released': original, 'adapted': adapted,
              'cer_change_points': 100 * (adapted['cer'] - original['cer']),
              'wer_change_points': 100 * (adapted['wer'] - original['wer'])}
    (args.output / 'pilot-metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in {'released', 'adapted'}}, indent=2), flush=True)


if __name__ == '__main__':
    main()
