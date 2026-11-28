"""Evaluate PaddleOCR-VL on the same local Jugantar validation crops."""

import argparse
from functools import partial
import json
from pathlib import Path
import runpy

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    helpers = runpy.run_path(str(Path(__file__).with_name('train-ocr-pilot.py')))
    model = AutoModelForImageTextToText.from_pretrained(args.base, local_files_only=True, dtype=torch.bfloat16,
                                                         attn_implementation='sdpa').to('cuda')
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    encoder = partial(helpers['encode_crop'], prompt='OCR:')
    measurements = helpers['evaluate'](model, processor, args.data, helpers['read_rows'](args.data, 'val'),
                                       'PaddleOCR-VL-1.6', encode=encoder)
    report = {'data_reference': 'Existing text on validation issues. No independent human transcription.',
              **measurements}
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'counts_by_issue'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
