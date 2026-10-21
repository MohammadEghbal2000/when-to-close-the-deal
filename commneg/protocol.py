"""One negotiation: non-blocking rounds, accept + acknowledgement, full trace.

Round t:  provider acts on DSO messages delivered by round t and sends m_t;
          m_t is available to the DSO in round t if on time (late: t + delay);
          DSO acts and sends d_t, available to the provider in round t+1
          if on time.
"""
import numpy as np
from .domain import Domain
from .channel import Channel, ON_TIME, LATE, LOST
from .provider import Provider
from .dso import DSOAgent
from .llm import MockLLM
from .llm_bank import BankLLM

_DOMAINS = {}


def get_domain(dcfg):
    if dcfg not in _DOMAINS:
        _DOMAINS[dcfg] = Domain(dcfg)
    return _DOMAINS[dcfg]


def seed_world(seed, dcfg):
    rng = np.random.default_rng([seed, 5])
    capacity = int(rng.choice([350, 400, 450, 500]))
    earliest = dcfg.s_vals[0] + dcfg.notice_min
    return capacity, earliest


def run_negotiation(cfg, seed, llm=None, keep_rows=True):
    dom = get_domain(cfg.domain)
    D = cfg.agent.deadline
    capacity, earliest = seed_world(seed, cfg.domain)
    ch = Channel(cfg.channel, seed, D)
    if llm is None:
        llm = BankLLM(cfg.llm, seed) if cfg.provider.utterance_source == "bank" else MockLLM(cfg.llm, seed)
    prov = Provider(dom, cfg.provider, cfg.llm, seed, D, capacity, earliest)
    dso = DSOAgent(dom, cfg, llm, capacity, earliest, seed)

    to_dso, to_prov = [], []            # (available_round, msg)
    rows, msgs_log = [], []
    end_round = D
    for t in range(1, D + 1):
        # ---- provider ----
        inbox_p = [m for (r, m) in to_prov if r <= t]
        out = prov.act(t, inbox_p)
        out.update(sender="prov", seq=t)
        st, late, k = ch.transmit(0, t, out["bytes"])
        msgs_log.append(dict(dir="p2d", t=t, kind=out["kind"], status=st, late=late, k=k,
                             fact=(out.get("utter") or {}).get("fact")))
        if st != LOST:
            to_dso.append((t + late, out))
        # ---- DSO ----
        inbox_d = [m for (r, m) in to_dso if r <= t]
        dout, row = dso.act(t, inbox_d, oracle=dict(U=prov.U, acc=prov.accept_mask(t + 1),
                                                     acc_fn=prov.accept_mask, thr_fn=prov.threshold,
                                                     chan=ch))
        dout.update(sender="dso", seq=t)
        st, late, k = ch.transmit(1, t, dout["bytes"])
        msgs_log.append(dict(dir="d2p", t=t, kind=dout["kind"], status=st, late=late, k=k))
        if st != LOST:
            to_prov.append((t + 1 + late, dout))
        if row is not None:
            l1 = float(np.abs(prov.w - row["w_hat"]).sum())
            row.update(seed=seed, E=int(l1 <= cfg.model.eps), l1=l1,
                       top_ok=int(np.argmax(row["w_hat"]) == np.argmax(prov.w)),
                       U_full=float(prov.U[row["b_full"]]), U_safe=float(prov.U[row["b_safe"]]),
                       U_exec=float(prov.U[row["b_exec"]]),
                       burst=int(ch.state[t]) if cfg.channel.name == "bursty" else 0)
            # common ground: does the provider's view of the DSO's offers match the model's
            # perfect-delivery assumption? (only TFT providers use this view)
            own_prev = sorted(s for s in dso.model.own if s < t)
            if own_prev:
                f = dso.model.own[own_prev[0]]
                row["cg_first_ok"] = int(prov.first_dso_u is not None
                                         and abs(prov.first_dso_u - prov.U[f]) < 1e-12)
            else:
                row["cg_first_ok"] = 1
            row["cg_lost"] = sum(m["status"] != ON_TIME for m in msgs_log
                                 if m["dir"] == "d2p" and m["kind"] == "offer" and m["t"] < t)
            row["tactic"] = cfg.provider.tactic
            rows.append(row)
        if prov.committed is not None and dso.committed is not None:
            end_round = t
            break

    # ---- outcome ----
    # Receipt rule: an offer is binding, so the contract exists once the proposer has
    # RECEIVED the accept (it commits on receipt). The ack only informs the accepter.
    # in_doubt: one side committed, the other never learned it (ack lost or deadline).
    pc, dc = prov.committed, dso.committed
    both = pc is not None and dc is not None
    conflict = both and pc != dc
    in_doubt = (pc is not None) != (dc is not None)
    consistent = (pc is not None or dc is not None) and not conflict
    inconsistent = conflict or in_doubt
    if consistent:
        b = dc if dc is not None else pc
        J, Uop, Upr = float(dom.J[b]), float(dom.Uop[b]), float(prov.U[b])
    else:
        b, J, Uop, Upr = None, dom.J0, 0.0, 0.0
    # cue support: a cue is supported iff its fact appears in a RECEIVED hint message
    received_facts = {m["fact"] for m in msgs_log if m["dir"] == "p2d" and m["fact"]
                      and m["status"] != LOST}
    n_cues = len(dso.cue_log)
    unsupported = sum(c["fact"] not in received_facts or c["hallucinated"] for c in dso.cue_log)
    p2d = [m for m in msgs_log if m["dir"] == "p2d"]
    res = dict(seed=seed, agreement=int(consistent), bid=b, J=J, Jt=J / dom.J0, Uop=Uop, Upr=Upr,
               rounds=end_round, commit_inconsistent=int(inconsistent), in_doubt=int(in_doubt),
               conflict=int(conflict),
               n_cues=n_cues, n_unsupported=unsupported,
               n_halluc=sum(c["hallucinated"] for c in dso.cue_log),
               miss_rate=float(np.mean([m["status"] != ON_TIME for m in p2d])),
               lost_rate=float(np.mean([m["status"] == LOST for m in p2d])),
               invalid_full=sum(bool(v["violations"]) for v in dso.validator_log),
               n_full=len(dso.validator_log), llm_calls=sum(llm.calls.values()),
               w_true=prov.w.tolist(), tactic=cfg.provider.tactic, channel=cfg.channel.name,
               link=cfg.channel.link, method=cfg.agent.method)
    if consistent:
        res.update(dom.details(dom.phys[b]))
    return res, (rows if keep_rows else None)
