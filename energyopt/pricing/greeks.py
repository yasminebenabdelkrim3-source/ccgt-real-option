"""Greeks of the Kirk price by central finite differences (smooth closed form)."""
from .spread import kirk


def kirk_greeks(F1, F2, K, s1, s2, rho, T, r=0.0, h=1e-4):
    base = dict(F1=F1, F2=F2, K=K, s1=s1, s2=s2, rho=rho, T=T, r=r)

    def bump(**kw):
        return kirk(**{**base, **kw})

    def d(name, step):
        return (bump(**{name: base[name] + step}) - bump(**{name: base[name] - step})) / (2 * step)

    e1, e2 = F1 * h, F2 * h
    cross = (bump(F1=F1 + e1, F2=F2 + e2) - bump(F1=F1 + e1, F2=F2 - e2)
             - bump(F1=F1 - e1, F2=F2 + e2) + bump(F1=F1 - e1, F2=F2 - e2)) / (4 * e1 * e2)
    return {
        "price": float(kirk(**base)),
        "delta_1": float(d("F1", e1)),
        "delta_2": float(d("F2", e2)),
        "gamma_11": float((bump(F1=F1 + e1) - 2 * kirk(**base) + bump(F1=F1 - e1)) / e1**2),
        "cross_gamma_12": float(cross),
        "vega_1": float(d("s1", 1e-4)),
        "vega_2": float(d("s2", 1e-4)),
        "d_rho": float(d("rho", 1e-4)),
    }
