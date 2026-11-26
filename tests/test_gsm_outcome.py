"""GSM._gsm_outcome: how a molecularGSM run ended, from its stdout."""
from mepd.pathminimizers.gsm import GSM

MAX_ITER = """ oi: 300 nmax: 3 TSnode0: 4 overlapn: 1
 opt_iters over: totalgrad: 0.147 gradrms: 0.0038 tgrads: 3562  ol(1): 0.56 max E:  93.4 Erxn: -43.3 nmax:  3 TSnode:  4    -max_iter-
"""
XTS = """ oi: 17 nmax: 4 TSnode0: 4 overlapn: 1
 opt_iters over: totalgrad: 0.052 gradrms: 0.0019 tgrads: 812  ol(1): 0.02 max E:  32.8 Erxn: -21.7 nmax:  4 TSnode:  4    -XTS-
"""
CRASHED = """ Opt step:  3  gqc: 0.020 ss: 0.182 (DMAX: 0.185) predE: -2.27  E(M): 27.49 gRMS: 0.0075
"""


def outcome(text, **kw):
    return GSM._gsm_outcome(text, **{"seeded": True, "early_stopped": False, "n_calls": 10, **kw})


def test_out_of_iterations_is_not_converged():
    o = outcome(MAX_ITER)
    assert (o["stop"], o["converged"], o["opt_iters"], o["gradrms"]) == ("max_iter", False, 300, 0.0038)


def test_the_xts_marker_means_converged_even_above_conv_tol():
    o = outcome(XTS)   # XTS runs end at gradrms ~2e-3, above conv_tol 5e-4
    assert (o["stop"], o["converged"], o["opt_iters"]) == ("XTS", True, 17)


def test_a_run_without_a_closing_line_is_unknown():
    o = outcome(CRASHED)
    assert (o["stop"], o["converged"]) == ("unknown", False)


def test_an_early_stop_is_never_converged():
    o = outcome(XTS, early_stopped=True)
    assert (o["stop"], o["converged"]) == ("early_stop", False)


# Four endings captured from p9 searches (numerics r2), mepd-paper p9 on AFH: the closing lines as GSM printed them.
UPHILL = """ max E: 241.151848 for node: 19
 opt_iters over: totalgrad: 0.152 gradrms: 0.0023 tgrads:  806  ol(0): 0.89 max E: 241.2 Erxn: 241.2 nmax: 19 TSnode: 15  

 oi: 15 nmax: 19 TSnode0: 15 overlapn: 0
"""   # RXN_0000012550-rep: the string's maximum on its end node, no interior TS, no marker printed
ENERGY_LIMIT = [
    """ considering early termination, emax/limit: 1469.2 550.0
 Exiting early (Opt Phase!
 opt_iters over: totalgrad: 5.012 gradrms: 0.0500 tgrads: 1320  ol(0): 0.00 max E: 1469.2 Erxn: 33.8 nmax:  8 TSnode:  0  
 oi: 26 nmax: 8 TSnode0: 0 overlapn: 0
""",   # RXN_0000126877-rep
    """ considering early termination, emax/limit: 1643.8 550.0
 Exiting early (Opt Phase!
 opt_iters over: totalgrad: 2.089 gradrms: 0.0389 tgrads: 3126  ol(0): 0.00 max E: 1643.8 Erxn: -66.6 nmax: 10 TSnode:  0  
 oi: 61 nmax: 10 TSnode0: 0 overlapn: 0
""",   # RXN_0000143162-n1, first GSM
    """ considering early termination, emax/limit: 695.5 550.0
 Exiting early (Opt Phase!
 opt_iters over: totalgrad: 2.641 gradrms: 0.0747 tgrads: 2944  ol(0): 0.00 max E: 695.5 Erxn: -66.6 nmax:  6 TSnode:  4  
 oi: 63 nmax: 6 TSnode0: 4 overlapn: 0
""",   # RXN_0000143162-n1, second GSM
]


def test_an_uphill_string_without_a_marker_is_named_and_not_converged():
    o = outcome(UPHILL)
    assert (o["stop"], o["converged"], o["opt_iters"], o["gradrms"]) == (
        "no marker: highest node not the TS node", False, 15, 0.0023)


def test_gsm_energy_limit_exit_is_named_and_not_converged():
    got = [outcome(t) for t in ENERGY_LIMIT]
    assert [(o["stop"], o["converged"]) for o in got] == [("exit early", False)] * 3
    assert [o["opt_iters"] for o in got] == [26, 61, 63]
    assert [o["gradrms"] for o in got] == [0.05, 0.0389, 0.0747]


def test_printed_exit_markers_are_read():
    for m in ("exit early", "multi-step-exit"):
        text = f" opt_iters over: totalgrad: 0.300 gradrms: 0.0100 tgrads: 500  ol(0): 0.10 max E: 50.0 Erxn: 1.0 nmax:  5 TSnode:  5    -{m}-\n oi: 40 nmax: 5 TSnode0: 5 overlapn: 0\n"
        o = outcome(text)
        assert (o["stop"], o["converged"], o["opt_iters"]) == (m, False, 40)


def test_a_closing_line_with_no_marker_and_the_peak_on_the_ts_node_is_no_marker():
    text = " opt_iters over: totalgrad: 0.300 gradrms: 0.0100 tgrads: 500  ol(0): 0.10 max E: 50.0 Erxn: 1.0 nmax:  5 TSnode:  5  \n oi: 40\n"
    assert (outcome(text)["stop"], outcome(text)["converged"]) == ("no marker", False)


def test_the_last_closing_line_decides_when_there_are_several():
    """opt_iters prints a bare closing line (at most -FL-) each time it returns to be restarted
    (gstring.cpp:7520-7522); the final one (748-775) comes after. An earlier -FL- must not win."""
    text = (" opt_iters over: totalgrad: 0.400 gradrms: 0.0090 tgrads: 300  ol(0): 0.10 max E: 40.0 Erxn: 5.0 nmax: 6 TSnode: 6  -FL-\n"
            " flatland! setting new start node to: 4\n"
            + UPHILL)
    o = outcome(text)
    assert (o["stop"], o["converged"], o["gradrms"]) == ("no marker: highest node not the TS node", False, 0.0023)


def test_the_exact_ts_reoptimization_line_is_not_a_closing_line():
    text = XTS + "\n will reoptimize TS to higher tolerance  0.00050 / 0.00100 \n opt_iters over (TS): gradrms: 0.0004 gradmax: 0.000900 tgrads:   40  ol(1): 0.02 max E:  32.7 \n"
    o = outcome(text)
    assert (o["stop"], o["converged"], o["gradrms"]) == ("XTS", True, 0.0019)
