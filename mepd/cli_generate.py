"""`mepd generate`: ask a generative model for structures, and check its answers with mepd's calculations.

    mepd generate models                                        # models mepd knows, and what each needs
    mepd generate request start.xyz end.xyz -o req              # write the request folder only (to run by hand)
    mepd generate ts start.xyz end.xyz --model geodesic -o out  # ask for TS guesses, then check each one
    mepd generate ts start.xyz end.xyz --model my-model.toml -n 10 -i gxtb.toml
    mepd generate check req answers -i gxtb.toml                # check a response made by hand

The pair must be in one atom order. A guess counts only when its TS optimization converges with one imaginary
mode and the IRC's minimized ends are the pair. See docs/generative-models.md and mepd/generative/models.py
for the model file.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer

generate_app = typer.Typer(help="Generative models: ask one for structures and check the answers.",
                           no_args_is_help=True)


def _engine(inputs: Optional[str]):
    import mepd

    return mepd.engine_from_profile(inputs) if inputs else mepd.engine("gxtb")


def _options(values: List[str]) -> dict:
    out = {}
    for v in values or []:
        if "=" not in v:
            raise typer.BadParameter(f"--option takes key=value (got {v!r})")
        k, val = v.split("=", 1)
        try:
            out[k.strip().replace("-", "_")] = json.loads(val)
        except ValueError:
            out[k.strip().replace("-", "_")] = val
    return out


def _pair(start: Path, end: Path, charge: Optional[int], multiplicity: Optional[int], task: str, n: int, seed: int,
          unmapped: bool):
    import mepd
    from mepd.generative import pair_request

    a = mepd.load(start, charge=charge, multiplicity=multiplicity)
    b = mepd.load(end, charge=charge, multiplicity=multiplicity)
    try:
        return pair_request(a, b, task=task, n=n, seed=seed, mapped=not unmapped)
    except ValueError as exc:
        raise typer.BadParameter(str(exc))


def _print_rows(rows: list[dict], score: dict) -> None:
    typer.echo(f"{'answer':>6}  {'status':<18} {'barrier':>8} {'imag':>8} {'rmsd':>6} {'wall':>6}")
    for r in rows:
        f = lambda x, fmt: "-" if x is None else format(x, fmt)  # noqa: E731
        typer.echo(f"{r['answer']:>6}  {r['status']:<18} {f(r['barrier_kcal'], '8.1f'):>8} "
                   f"{f(r['imaginary_cm'], '8.0f'):>8} {f(r['guess_rmsd'], '6.2f'):>6} {f(r.get('wall_s'), '6.0f'):>6}")
        if r.get("irc_ends") and r["status"] != "pass":
            typer.echo(f"        joins {r['irc_ends'][0]}  and  {r['irc_ends'][1]}")
    lo = score["lowest_barrier_kcal"]
    typer.echo(f"{score['pass']} of {score['answers']} pass"
               + (f"; lowest confirmed barrier {lo:.1f} kcal/mol" if lo is not None else ""))


@generate_app.command("models")
def models_cmd(as_json: bool = typer.Option(False, "--json", help="Print JSON.")):
    """The models mepd knows: built-in ones and the model files in the user's config folder."""
    from mepd.generative.models import all_models, model_dir

    ms = all_models()
    if as_json:
        typer.echo(json.dumps([{"name": m.name, "label": m.label, "summary": m.summary, "tasks": list(m.tasks),
                                "reads": list(m.reads), "license": m.license, "references": list(m.references),
                                "gpu": m.gpu, "source": m.source} for m in ms.values()], indent=1))
        return
    for m in ms.values():
        typer.echo(f"{m.name:<20} {', '.join(m.tasks):<24} {m.license or '-':<12} {m.summary}")
    typer.echo(f"Model files go in {model_dir()} (format: mepd/generative/models.py).")


@generate_app.command("request")
def request_cmd(
        start: Optional[Path] = typer.Argument(None, help="Reactant xyz."),
        end: Optional[Path] = typer.Argument(None, help="Product xyz, same atom order."),
        from_channels: Optional[Path] = typer.Option(None, "--from-channels", help="A `mepd channels` output "
                                                     "folder: its ends, TSs, IRC paths and barriers as the pieces."),
        routes: str = typer.Option("lowest", "--routes", help="With --from-channels: lowest | all."),
        output: Path = typer.Option(..., "--output", "-o", help="Folder to write the request to."),
        task: str = typer.Option("ts", "--task", help="What to ask for (ts, path)."),
        n: int = typer.Option(1, "-n", help="How many answers to ask for."),
        seed: int = typer.Option(0, "--seed"),
        charge: Optional[int] = typer.Option(None, "--charge"),
        multiplicity: Optional[int] = typer.Option(None, "--multiplicity"),
        unmapped: bool = typer.Option(False, "--unmapped", help="The atom order is not an atom mapping.")):
    """Write the request folder a model would get, without running one."""
    from mepd.generative import channels_request, write_request

    try:
        if from_channels is not None:
            req = channels_request(from_channels, task="molecule" if task == "ts" else task, routes=routes, n=n,
                                   seed=seed)
        elif start is None or end is None or not start.exists() or not end.exists():
            raise typer.BadParameter("give a reactant and a product xyz, or --from-channels")
        else:
            req = _pair(start, end, charge, multiplicity, task, n, seed, unmapped)
        folder = write_request(req, output)
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)
    kinds = {k: len(req.of_kind(k)) for k in ("structure", "pair", "ts", "path")}
    typer.echo(f"Request ({req.task}) written to {folder}: " + ", ".join(f"{v} {k}" for k, v in kinds.items() if v)
               + (f"; objective {json.dumps(req.objective)}" if req.objective else ""))


@generate_app.command("ts")
def ts_cmd(
        start: Path = typer.Argument(..., exists=True, help="Reactant xyz."),
        end: Path = typer.Argument(..., exists=True, help="Product xyz, same atom order."),
        model: str = typer.Option("geodesic", "--model", "-m", help="Model name, model .toml, or pkg.mod:func."),
        output: Path = typer.Option(..., "--output", "-o", help="Output folder."),
        n: int = typer.Option(1, "-n", help="How many guesses to ask for."),
        seed: int = typer.Option(0, "--seed"),
        inputs: Optional[str] = typer.Option(None, "--inputs", "-i", help="Profile (.toml) of the engine that "
                                             "checks the guesses. Default: g-xTB."),
        option: List[str] = typer.Option([], "--option", help="key=value passed to the model (repeatable)."),
        charge: Optional[int] = typer.Option(None, "--charge"),
        multiplicity: Optional[int] = typer.Option(None, "--multiplicity"),
        unmapped: bool = typer.Option(False, "--unmapped", help="The atom order is not an atom mapping."),
        no_check: bool = typer.Option(False, "--no-check", help="Only collect the guesses."),
        no_stereo: bool = typer.Option(False, "--no-stereo", help="Compare IRC ends by bonds only.")):
    """TS guesses for a pair from a model, each checked by TS optimization and IRC."""
    from mepd.generative import check_ts, run, score_table

    req = _pair(start, end, charge, multiplicity, "ts", n, seed, unmapped)
    eng = _engine(inputs)
    try:
        resp = run(model, req, output, engine=eng, options=_options(option))
    except (KeyError, ValueError, RuntimeError) as exc:
        typer.echo(str(exc).strip("'\""), err=True)
        raise typer.Exit(1)
    typer.echo(f"{len(resp.answers)} guess(es) from {model} in {resp.folder}")
    if no_check:
        return
    rows = check_ts(req, resp, eng, output, stereo=not no_stereo)
    _print_rows(rows, score_table(rows))


@generate_app.command("check")
def check_cmd(
        request: Path = typer.Argument(..., exists=True, help="Request folder."),
        response: Path = typer.Argument(..., exists=True, help="Response folder (response.json + files)."),
        output: Optional[Path] = typer.Option(None, "--output", "-o", help="Where to write check.json "
                                              "(default: the response folder)."),
        inputs: Optional[str] = typer.Option(None, "--inputs", "-i", help="Engine profile. Default: g-xTB."),
        no_stereo: bool = typer.Option(False, "--no-stereo")):
    """Check a response made outside mepd against its request."""
    from mepd.generative import check_ts, read_request, read_response, score_table

    try:
        req, resp = read_request(request), read_response(response)
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)
    if req.task != "ts":
        typer.echo(f"Only task 'ts' has a check so far (this request asks for '{req.task}').", err=True)
        raise typer.Exit(1)
    rows = check_ts(req, resp, _engine(inputs), output or response, stereo=not no_stereo)
    _print_rows(rows, score_table(rows))
