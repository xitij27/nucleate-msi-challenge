"""
TRIAGE-SIMULATION: Wer braucht wirklich einen IHC/PCR-Test?

Idee:
  - Score sicher niedrig (sicher MSS)  -> KEIN Reflex-Test ...
  - ... aber ein zufaelliger Anteil davon wird trotzdem getestet (AUDIT = Qualitaetskontrolle)
  - Score unsicher oder hoch            -> normaler Test (IHC/PCR) wie bisher
  (Positive/hohe Scores werden IMMER getestet: Therapie- und Lynch-Entscheidung braucht Bestaetigung.)

Aufruf (im Repo-Ordner nucleate-hackathon-msi):
  python triage_sim.py                                   echte OOF von results/oof/wp7_glmm.csv
  python triage_sim.py oof results/oof/probe_phikon.csv  anderes Experiment
  python triage_sim.py 0.90                              Simulation eines Modells mit AUROC 0.90
Ergebnis: triage_results.png  + Zahlen im Terminal

Alles was du anpassen willst, steht hier oben:
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binom

# ======================= PARAMETER ZUM SPIELEN =======================
TARGET_SENS   = 0.95    # min. Anteil MSI-Patienten, die NICHT in der "kein Test"-Zone landen duerfen
AUDIT_RATE    = 0.10    # Anteil der sicheren MSS-Faelle, die zufaellig trotzdem getestet werden
PATIENTS_YEAR = 1000    # angenommene Darmkrebs-Faelle pro Jahr in einer Pathologie
MSI_PREV      = 0.15    # MSI-Haeufigkeit in der Zielklinik
N_BOOT        = 2000    # Bootstrap-Wiederholungen fuer Konfidenzintervalle
SEED          = 0
# =====================================================================

import sys, os
from scipy.stats import norm
rng = np.random.default_rng(SEED)
# Optional: "python triage_sim.py 0.90" simuliert ein Modell mit AUROC 0.90 (binormales Modell)
SIM_AUC = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "oof" else None
if SIM_AUC:
    n = PATIENTS_YEAR; y = (rng.random(n) < MSI_PREV).astype(int)
    dprime = np.sqrt(2) * norm.ppf(SIM_AUC)
    s = 1 / (1 + np.exp(-(rng.normal(0, 1, n) + dprime * y)))
    print(f"*** SIMULATION: Modell mit AUROC {SIM_AUC}, {n} Patienten, MSI {MSI_PREV:.0%} ***")
else:
    # Team-Repo-Format: results/oof/<name>.csv (Logits je Seed) + derived/patients.csv (Labels)
    OOF = sys.argv[2] if len(sys.argv) > 2 else "results/oof/wp7_glmm.csv"
    o = pd.read_csv(OOF).set_index("patient_id")
    lab = pd.read_csv("derived/patients.csv").set_index("patient_id")
    lab = lab[lab.split == "train"]
    o = o.loc[o.index.intersection(lab.index)]
    y = (lab.loc[o.index, "label"] == "MSIMUT").astype(int).values
    s = 1 / (1 + np.exp(-o.mean(axis=1).values))      # Mittel der Seeds, Logit -> Wahrscheinlichkeit
    print(f"*** Echte Out-of-Fold-Vorhersagen aus {OOF}: {len(y)} Patienten, {y.sum()} MSI ***")


def threshold_for_sens(y, s, target):
    """Hoechste Schwelle, bei der noch >= target der MSI-Faelle darueber liegen."""
    msi_scores = np.sort(s[y == 1])
    k = int(np.floor((1 - target) * len(msi_scores)))   # so viele MSI duerfen darunter liegen
    return msi_scores[k] if k < len(msi_scores) else msi_scores[-1]


def triage(y, s, t, audit):
    low = s < t
    n = len(y)
    return dict(
        frac_ruled_out=low.mean(),                                     # Anteil "kein Reflex-Test"
        tests_saved=low.mean() * (1 - audit),                          # eingesparte Tests (nach Audit)
        sens=1 - (low & (y == 1)).sum() / max(1, (y == 1).sum()),      # ohne Audit-Rettung
        sens_with_audit=1 - (low & (y == 1)).sum() * (1 - audit) / max(1, (y == 1).sum()),
        npv=1 - (low & (y == 1)).sum() / max(1, low.sum()),            # wie "sauber" ist die kein-Test-Zone
        mss_spared=(low & (y == 0)).sum() / max(1, (y == 0).sum()),    # Anteil MSS ohne unnoetigen Test
    )


# ---------- 1) Schwelle + Kennzahlen mit Bootstrap-CI ----------
t = threshold_for_sens(y, s, TARGET_SENS)
point = triage(y, s, t, AUDIT_RATE)
boots = []
for _ in range(N_BOOT):
    i = rng.integers(0, len(y), len(y))
    boots.append(triage(y[i], s[i], t, AUDIT_RATE))   # Schwelle fix -> ehrliche Unsicherheit der Raten
B = pd.DataFrame(boots)

print(f"\nSchwelle (Ziel-Sensitivitaet {TARGET_SENS:.0%}): Score < {t:.3f} -> kein Reflex-Test")
print(f"{'Kennzahl':38s} {'Wert':>7s}   95%-CI")
lab = {"frac_ruled_out": "Anteil Patienten in 'kein Test'-Zone", "tests_saved": f"Eingesparte Tests (Audit {AUDIT_RATE:.0%})",
       "sens": "Sensitivitaet (ohne Audit)", "sens_with_audit": "Sensitivitaet (Audit faengt mit)",
       "npv": "NPV der 'kein Test'-Zone", "mss_spared": "MSS-Patienten ohne unnoetigen Test"}
for k, v in point.items():
    lo, hi = np.percentile(B[k], [2.5, 97.5])
    print(f"{lab[k]:38s} {v:7.1%}   [{lo:.1%} - {hi:.1%}]")

# ---------- 2) Was heisst das fuer eine Klinik pro Jahr? ----------
n_low = PATIENTS_YEAR * point["frac_ruled_out"]
n_audit = n_low * AUDIT_RATE
miss_rate = 1 - point["npv"]
print(f"\nPro Jahr bei {PATIENTS_YEAR} Patienten:")
print(f"  ~{PATIENTS_YEAR * point['tests_saved']:.0f} Tests gespart, ~{n_audit:.0f} Audit-Tests in der sicheren Zone")
print(f"  erwartete uebersehene MSI (ohne Audit-Treffer): ~{n_low * miss_rate * (1 - AUDIT_RATE):.1f}")

# ---------- 3) Audit-Statistik: was lernt man aus der Stichprobe? ----------
# a) Regel der Drei: 0 Fehler in n Audit-Faellen -> Fehlerrate < 3/n (95%)
for n in [30, 100, 300]:
    print(f"  Audit n={n:3d} ohne MSI-Fund -> wahre Fehlerrate in der Zone < {3 / n:.1%} (95%)")


# b) Drift-Erkennung: wie viele Audit-Faelle bis man einen Anstieg der Fehlerrate bemerkt?
def power(n, p0, p1, alpha=0.05):
    k_crit = binom.ppf(1 - alpha, n, p0) + 1          # ab so vielen Funden Alarm
    return 1 - binom.cdf(k_crit - 1, n, p1)


p0 = max(miss_rate, 0.005)
ns = np.arange(10, 601, 10)
curves = {p1: [power(n, p0, p1) for n in ns] for p1 in sorted({min(p0 * 2, .9), min(p0 * 4, .9)})}
for p1, pw in curves.items():
    n80 = next((n for n, p in zip(ns, pw) if p >= 0.8), None)
    msg = f"{n80} Audit-Faelle (= {n80 / max(n_audit, 1):.1f} Jahre)" if n80 else ">600 Faelle"
    print(f"  Fehlerrate steigt {p0:.1%} -> {p1:.1%}: 80% Erkennungschance nach {msg}")

# ---------- 4) Abbildung ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
bins = np.linspace(s.min(), s.max(), 30)
ax[0].hist(s[y == 0], bins, alpha=.6, label="MSS", color="#4C78A8")
ax[0].hist(s[y == 1], bins, alpha=.8, label="MSI", color="#E45756")
ax[0].axvspan(s.min(), t, color="#54A24B", alpha=.12, label=f"kein Reflex-Test\n(+{AUDIT_RATE:.0%} Audit)")
ax[0].axvline(t, color="k", ls="--")
ax[0].set(title="Score-Verteilung & Triage-Zonen", xlabel="Modell-Score (MSI-Wahrsch.)", ylabel="Patienten")
ax[0].legend(fontsize=8)

targets = np.linspace(0.80, 1.0, 21)
res = [triage(y, s, threshold_for_sens(y, s, ts), AUDIT_RATE) for ts in targets]
ax[1].plot([r["sens"] for r in res], [r["tests_saved"] for r in res], "o-", color="#4C78A8", label="ohne Audit-Rettung")
ax[1].plot([r["sens_with_audit"] for r in res], [r["tests_saved"] for r in res], "s-", color="#54A24B", label="mit Audit")
ax[1].set(title="Trade-off: Sicherheit vs. Einsparung", xlabel="Sensitivitaet fuer MSI", ylabel="Anteil eingesparter Tests")
ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)

for p1, pw in curves.items():
    ax[2].plot(ns, pw, label=f"Fehlerrate {p0:.1%} -> {p1:.1%}")
ax[2].axhline(.8, color="gray", ls=":")
ax[2].set(title="Audit: Wie schnell faellt eine Verschlechterung auf?", xlabel="Anzahl Audit-Tests", ylabel="Erkennungs-Wahrscheinlichkeit")
ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"triage_results{'_sim' + str(SIM_AUC) if SIM_AUC else '_' + os.path.basename(OOF)[:-4]}.png", dpi=150)
print("\nAbbildung gespeichert (triage_results*.png)")
