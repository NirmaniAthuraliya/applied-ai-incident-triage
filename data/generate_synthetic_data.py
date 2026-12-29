import os
import random
import pandas as pd

random.seed(42)

INCIDENT_TYPES = ["fall_hazard", "electrical", "equipment_malfunction", "chemical_spill", "near_miss"]
ZONES = ["Zone_A_Excavation", "Zone_B_Structural", "Zone_C_Electrical", "Zone_D_Warehouse"]
EQUIPMENT = ["crane", "scaffolding", "generator", "forklift", "none"]
SHIFTS = ["morning", "afternoon", "night"]

# Fabricated PII pools for testing redaction (100% synthetic)
FAKE_NAMES = ["Kamal Perera", "Nimal Silva", "Saman Fernando", "Ruwan Jayawardena", "Amila Bandara"]
FAKE_DOMAINS = ["example-site.test", "synth-corp.test"]

def assign_severity(inc_type: str, injury: int, equipment: str, shift: str) -> str:
    score = 0
    if injury == 1:
        score += 3
    if inc_type in ["electrical", "chemical_spill"]:
        score += 2
    elif inc_type in ["fall_hazard", "equipment_malfunction"]:
        score += 1
    if equipment in ["crane", "generator"]:
        score += 1
    if shift == "night":
        score += 1

    if score >= 5:
        return "Critical"
    if score >= 3:
        return "High"
    if score >= 2:
        return "Medium"
    return "Low"

def generate_dataset(n_rows: int = 1200) -> pd.DataFrame:
    rows = []
    for i in range(1, n_rows + 1):
        inc_type = random.choice(INCIDENT_TYPES)
        zone = random.choice(ZONES)
        equip = random.choice(EQUIPMENT)
        shift = random.choice(SHIFTS)
        injury = 1 if random.random() < 0.22 else 0
        workers_affected = random.randint(1, 5) if injury else random.randint(0, 2)

        severity = assign_severity(inc_type, injury, equip, shift)

        # Fabricated PII embedded in free-text narrative for FM redaction testing
        reporter = random.choice(FAKE_NAMES)
        emp_id = f"EMP-{random.randint(10000, 99999)}"
        phone = f"+94-77-{random.randint(100, 999)}-{random.randint(1000, 9999)}"
        email = f"{reporter.lower().replace(' ', '.')}@{random.choice(FAKE_DOMAINS)}"

        narrative = (
            f"Reported by {reporter} ({emp_id}, {phone}, {email}). "
            f"Observed {inc_type.replace('_', ' ')} in {zone} involving {equip} during {shift} shift. "
            f"Injury reported: {'Yes' if injury else 'No'}."
        )

        rows.append({
            "incident_id": f"INC-{i:04d}",
            "incident_type": inc_type,
            "zone": zone,
            "equipment": equip,
            "shift": shift,
            "injury_reported": injury,
            "workers_affected": workers_affected,
            "severity": severity,
            "narrative": narrative,
        })

    return pd.DataFrame(rows)

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_dataset(1200)
    output_path = "data/synthetic_incidents.csv"
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} synthetic records at {output_path}")
    print("\nClass distribution:\n", df["severity"].value_counts())
