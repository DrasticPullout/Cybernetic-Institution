"""Who adapts faster when the world changes? Score = log-score gain over the market price, in thousandths per event.
Streams of 6 signals, one carrying an edge. 'flip': its direction reverses. 'jump': the edge moves to another signal. Changes every 250 events.
usage: python3 adapt.py train KIND SECONDS | test"""
import sys, time
import numpy as np, torch, torch.nn as nn
S, SZ = 6, .8
def stream(kind, B, T, g, fixed=None):
    x = g.normal(0, .7, (B, T, S)); lm = g.uniform(-1.4, 1.4, (B, T)); k = np.zeros(B, int); s = g.choice([-1, 1], B) if kind != "stable" else np.ones(B, int); eff = np.zeros((B, T))
    if kind == "jump": k = g.integers(0, S, B)
    for t in range(T):
        ch = np.full(B, t % fixed == 0 and t > 0) if fixed else g.random(B) < 1 / 250
        if ch.any() and kind == "flip": s = np.where(ch, -s, s)
        if ch.any() and kind == "jump": k = np.where(ch, (k + g.integers(1, S, B)) % S, k); s = np.where(ch, g.choice([-1, 1], B), s)
        eff[:, t] = SZ * s * x[np.arange(B), t, k]
    y = (g.random((B, T)) < 1 / (1 + np.exp(-(lm + eff)))).astype(float); return x, lm, y, eff
def feats(x, lm, y):
    r = y - 1 / (1 + np.exp(-lm)); h = np.concatenate([x * r[..., None], x, r[..., None]], -1); h = np.concatenate([np.zeros_like(h[:, :1]), h[:, :-1]], 1)   # only past outcomes
    return torch.tensor(np.concatenate([x, lm[..., None], h], -1), dtype=torch.float32)
class Net(nn.Module):
    def __init__(s, mem):
        super().__init__(); s.mem = mem; s.g = nn.GRU(3 * S + 2, 64, batch_first=True) if mem else None
        s.o = nn.Sequential(nn.Linear(64 if mem else S + 1, 64), nn.ReLU(), nn.Linear(64, S if mem else 1))
    def forward(s, f):
        if not s.mem: return s.o(f[..., :S + 1])[..., 0]
        return (s.o(s.g(f)[0]) * f[..., :S]).sum(-1)
def train(kind, secs):
    torch.manual_seed(0); torch.set_num_threads(1); g = np.random.default_rng(hash(kind) % 1000 if False else {"stable": 1, "flip": 2, "jump": 3}[kind]); m = Net(kind != "stable"); op = torch.optim.Adam(m.parameters(), 3e-3); t0 = time.time(); n = 0
    while time.time() - t0 < secs:
        for q in op.param_groups: q["lr"] = 3e-3 * max(.05, 1 - (time.time() - t0) / secs)
        x, lm, y, _ = stream(kind, 64, 300, g); l = nn.functional.binary_cross_entropy_with_logits(torch.tensor(lm, dtype=torch.float32) + m(feats(x, lm, y)), torch.tensor(y, dtype=torch.float32))
        op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); op.step(); n += 1
    torch.save(m.state_dict(), f"models_{kind}.pt"); print("trained", kind, "on", n * 64 * 300, "events; weights", sum(p.numel() for p in m.parameters()))
def community(x, lm, y, g, C=12):
    """12 live learners, no pretraining. Beliefs over 6 signals x 2 directions + no edge, plus influence by being right."""
    R, T = lm.shape; H = 2 * S + 1; pr = np.full(H, .5 / (2 * S)); pr[-1] = .5; B = np.tile(pr, (R, C, 1)); f = np.ones((R, C)) / C
    hz = 10 ** g.uniform(-3, -1, (R, C, 1)); sz = g.uniform(.3, 1.2, (R, C, 1)); out = np.zeros((R, T)); sg = lambda z: 1 / (1 + np.exp(-z))
    for t in range(T):
        B = (1 - hz) * B + hz * pr; d = sz * x[:, t, None, :]; L = lm[:, t, None, None]; Q = np.concatenate([sg(L + d), sg(L - d), np.broadcast_to(sg(L), (R, C, 1))], 2)
        qi = (B * Q).sum(2); out[:, t] = (f * qi).sum(1); yy = y[:, t, None]
        B *= np.where(yy[..., None] > 0, Q, 1 - Q); B /= B.sum(2, keepdims=True); f = f * np.where(yy > 0, qi, 1 - qi); f = .99 * f / f.sum(1, keepdims=True) + .01 / C
    return out
def test():
    g = np.random.default_rng(77); ns = {}
    for k in ("stable", "flip", "jump"): m = Net(k != "stable"); m.load_state_dict(torch.load(f"models_{k}.pt")); m.eval(); ns[k] = m
    print("community live numbers:", 12 * (2 * S + 1 + 1), "| cells in jobs3, each:", 4 * 19 + 4 + 3 + 9 + 9, "x 26 =", 26 * 101)
    for kind in ("flip", "jump"):
        x, lm, y, eff = stream(kind, 400, 2000, g, fixed=250); mk = 1 / (1 + np.exp(-lm)); sc = lambda p: 1000 * (np.log(np.where(y > 0, p, 1 - p)) - np.log(np.where(y > 0, mk, 1 - mk))); P = {"knows the truth": 1 / (1 + np.exp(-(lm + eff)))}
        with torch.no_grad():
            for k, nm in (("stable", "pretrained, no memory"), ("flip", "pretrained+memory, saw flips"), ("jump", "pretrained+memory, saw jumps")): P[nm] = 1 / (1 + np.exp(-(lm + ns[k](feats(x, lm, y)).double().numpy())))
        P["live community of 12"] = community(x, lm, y, g)
        for nm, p in P.items():
            z = sc(p)[:, 250:].reshape(-1, 250); w = [z[:, a:b].mean() for a, b in ((0, 25), (25, 50), (50, 100), (100, 250))]; se = z.mean(1).std() / len(z) ** .5
            print(f"{kind:5s} {nm:30s} overall {z.mean():+6.1f} +/- {1.96*se:.1f} | events after change 0-25 {w[0]:+6.1f}  25-50 {w[1]:+6.1f}  50-100 {w[2]:+6.1f}  100-250 {w[3]:+6.1f}")
    x, lm, y, _ = stream("flip", 1, 3000, g); t = time.perf_counter(); community(x, lm, y, g); print("community time per full update: %.3f ms" % ((time.perf_counter() - t) / 3))
if __name__ == "__main__": train(sys.argv[2], float(sys.argv[3])) if sys.argv[1] == "train" else test()
