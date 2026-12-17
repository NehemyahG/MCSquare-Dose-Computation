"""Command line: flashmc run CASE or flashmc prepare CASE."""
import argparse
import logging
from .simulation import run_case


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for action in ('run','prepare'):
        p=sub.add_parser(action)
        p.add_argument('case')
        p.add_argument('--output-dir',default=None,help='New run directory')
        p.add_argument('--output-name',default=None,help='Dose export stem (no extension)')
        p.add_argument('--let-output-name',default=None,help='Optional LET export stem')
        p.add_argument('--name',default=None,help='Descriptive simulation label')
    args=parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    result=run_case(args.case,output_dir=args.output_dir,output_name=args.output_name,
                    let_output_name=args.let_output_name,name=args.name,
                    prepare_only=args.action=='prepare')
    if args.action=='prepare':
        print(f'Native MCsquare inputs prepared: {result}')
    else:
        print(f'Dose saved: {result.output_dir}; shape zyx={result.dose_gy.shape}, max={result.dose_gy.max():.6g} Gy')
    return 0
