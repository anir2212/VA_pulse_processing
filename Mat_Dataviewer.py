from scipy.io import loadmat
import numpy as np

data = loadmat('pwdb_data.mat', squeeze_me=True, struct_as_record=False)
pwdb = data['data']
print(pwdb)

# haemods is (4374,) — array of structs, one per subject
haemods = pwdb.haemods   # shape (4374,)

# Each element is one subject's struct
# Access a field across all subjects like this:
ages = np.array([haemods[i].age for i in range(len(haemods))])

# General pattern for extracting any field
def extract_field(haemods, field_name):
    return np.array([getattr(haemods[i], field_name) 
                     for i in range(len(haemods))]).flatten()

ages   = extract_field(haemods, 'age')
sbp    = extract_field(haemods, 'SBP_b')    # brachial SBP
dbp    = extract_field(haemods, 'DBP_b')    # brachial DBP
cfpwv  = extract_field(haemods, 'PWV_cf')   # ground truth
hr     = extract_field(haemods, 'HR')
ai     = extract_field(haemods, 'AI_b')     # augmentation index at brachial

print(f"Ages   : {ages[:5]}")
print(f"SBP_b  : {sbp[:5]}")
print(f"DBP_b  : {dbp[:5]}")
print(f"PWV_cf : {cfpwv[:5]}")

print(f"Total subjects : {len(ages)}")
print(f"Age range      : {int(ages.min())} – {int(ages.max())} years")
print(f"Unique ages    : {sorted(np.unique(ages).astype(int))}")
print(f"\nAge counts:")
for age in sorted(np.unique(ages).astype(int)):
    count = int(np.sum(ages == age))
    print(f"  {age} years : {count} subjects")

print(f"\nFirst 10 ages  : {ages[:10].astype(int)}")
print(f"Last  10 ages  : {ages[-10:].astype(int)}")