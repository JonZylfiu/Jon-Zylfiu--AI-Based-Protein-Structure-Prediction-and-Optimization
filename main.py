from shared import hp_energy, is_valid_fold, to_hp

print(hp_energy("HH", [(0, 0, 0), (1, 0, 0)]))  # 0: consecutive H residues

print(hp_energy(
    "HPPH",
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
))  # -1: the two H residues touch across the fold


print(is_valid_fold("HPPH", [(0, 0), (1, 0), (1, 1), (0, 1)]))  # True
print(is_valid_fold("HPP",  [(0, 0), (1, 0), (0, 0)]))          # False: overlap
print(is_valid_fold("HP",   [(0, 0), (1, 1)]))                  # False: diagonal bond


print(to_hp("AVKD"))  # "HHPP"
print(to_hp("HP"))    # "PH" because histidine maps to P and proline maps to H
