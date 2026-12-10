"""Run the built-in tool-calling agent; --model names a model preset (evoab models)."""
import argparse
from evoab import AgentConfig, SessionConfig, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', required=True)
    parser.add_argument('--env-url', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--max-turns', type=int, default=0)
    args = parser.parse_args()
    result = run(SessionConfig(benchmark=args.benchmark, env_url=args.env_url,
                               max_turns=args.max_turns,
                               agent=AgentConfig(model=args.model)))
    print(result.task_success, result.session_dir)


if __name__ == '__main__':
    main()
