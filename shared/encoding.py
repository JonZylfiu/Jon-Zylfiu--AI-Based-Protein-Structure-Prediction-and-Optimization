
HYDROPHOBIC = frozenset("GAPVLIMFYW")
POLAR = frozenset("STCNQKHRDE")

def to_hp(sequence: str) -> str:
    """Convert the amino acid sequence to HP."""
    sequence = sequence.strip().upper()
    if not sequence:
        raise ValueError("Amino acid sequence is empty")

    hp_sequence = []
    for residue in sequence:
        if residue in HYDROPHOBIC:
            hp_sequence.append("H")
        elif residue in POLAR:
            hp_sequence.append("P")
        else:
            raise ValueError(f"Invalid amino acid code: {residue!r}")

    return "".join(hp_sequence)

