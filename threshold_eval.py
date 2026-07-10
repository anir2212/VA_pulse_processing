import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, confusion_matrix
from scipy.stats import pointbiserialr, mannwhitneyu
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv("/Users/manirudh/Desktop/Synapxe/Pulse-processing /tcm_model_predictions.csv")

print(f"Subjects: {len(df)}")
print(f"Wiry probability range: {df['wiry_probability'].min():.3f} – {df['wiry_probability'].max():.3f}")
print(f"VA-CA range: {df['va_minus_ca'].min():.1f} – {df['va_minus_ca'].max():.1f}")

# First check: does wiry probability correlate with VA-CA at all?
r, p = pointbiserialr(df['wiry_probability'], df['va_minus_ca'])
print(f"\nCorrelation: wiry_probability vs va_minus_ca: r={r:.3f}  p={p:.4f}")

# Define "high vascular age" = VA-CA > 0 (vascularly older than chronological age)
df['high_va'] = (df['va_minus_ca'] > 0).astype(int)
print(f"\nHigh VA (VA-CA > 0): {df['high_va'].sum()} / {len(df)} ({df['high_va'].mean():.1%})")
print(f"Mean wiry prob — high VA: {df[df['high_va']==1]['wiry_probability'].mean():.3f}")
print(f"Mean wiry prob — low VA:  {df[df['high_va']==0]['wiry_probability'].mean():.3f}")
_, p_mw = mannwhitneyu(df[df['high_va']==1]['wiry_probability'],
                        df[df['high_va']==0]['wiry_probability'])
print(f"Mann-Whitney p: {p_mw:.4f}")

# Sweep thresholds — find best alignment with VA-CA > 0
print(f"\n{'Threshold':>10} {'Wiry%':>7} {'AUROC':>7} {'F1':>6} {'Acc':>6} {'Agree%':>8} {'Prec(wiry)':>11} {'Rec(wiry)':>10}")
print("─"*75)

best_f1 = 0; best_thresh = 0.5

for thresh in np.arange(0.05, 0.90, 0.05):
    pred = (df['wiry_probability'] >= thresh).astype(int)
    # Alignment with high VA
    agree = (pred == df['high_va']).mean()
    try:
        auc  = roc_auc_score(df['high_va'], df['wiry_probability'])
        f1   = f1_score(df['high_va'], pred, zero_division=0)
        acc  = accuracy_score(df['high_va'], pred)
        cm   = confusion_matrix(df['high_va'], pred)
        prec = cm[1,1] / (cm[0,1]+cm[1,1]+1e-9)
        rec  = cm[1,1] / (cm[1,0]+cm[1,1]+1e-9)
    except:
        continue
    n_wiry = pred.sum()
    flag = " ←" if f1 > best_f1 else ""
    if f1 > best_f1:
        best_f1 = f1; best_thresh = thresh
    print(f"{thresh:>10.2f} {n_wiry/len(df):>7.1%} {auc:>7.3f} {f1:>6.3f} "
          f"{acc:>6.3f} {agree:>8.3f} {prec:>11.3f} {rec:>10.3f}{flag}")

print(f"\nBest threshold by F1 alignment with VA-CA>0: {best_thresh:.2f}")