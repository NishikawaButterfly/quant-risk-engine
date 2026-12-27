# Contributing

Reports of wrong results, questions and pull requests are welcome.

Do not put the details of a security problem in an issue. Open one that says only
that there is a problem, and a private report will be opened for you.

## Report a wrong result

Open an issue with the smallest set of prices that shows it, the command or the call, the
version (`quantrisk --version`), and the value that you expected with the reason for it: a
formula, a source, or a calculation of your own. Use made-up data. Do not send data of a
real portfolio or client.

## Set up and check

Python 3.12 or later is required.

```bash
python -m venv .venv
# Activate .venv with the command for your shell, then:
python -m pip install -e ".[dev]"

ruff format --check .
ruff check .
mypy
coverage run -m unittest discover -s tests
coverage report --fail-under=90
```

CI runs the same commands.

## Propose a change

- Open an issue first for a change of a result, of a file format or of a public function. It is cheaper to agree on it before it is written.
- Write the test first, and see it fail without your change.
- A change of a formula changes the [methodology](docs/methodology.md) too, with its source. Test it against a value worked out in another way, not against the output of the program.
- NumPy and SciPy are the only packages that the engine needs. Another one needs a good reason.
- Add a line under *Unreleased* in the [changelog](CHANGELOG.md), for the people who use the program and do not read its code.
- Keep one subject in each pull request. Say what was wrong, what changes, how you checked it, and what it does not cover.

Contributions are published under the [license](LICENSE) of the project.
