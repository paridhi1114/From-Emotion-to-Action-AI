import pandas as pd

# Load predictions
df = pd.read_csv("../outputs/predictions_step1.csv")

# Also load test data for context
test = pd.read_csv("../data/test_clean.csv")

df = df.merge(test, on="id")

# ---------------- DECISION FUNCTION ----------------

def decide_action(row):
    emotion = row['predicted_state']
    intensity = row['predicted_intensity']
    stress = row['stress_level']
    energy = row['energy_level']
    time = row['time_of_day']

    # HIGH STRESS → calming
    if stress >= 4:
        return "box_breathing", "now"

    # LOW ENERGY → rest
    if energy <= 2:
        if time in ["night", "evening"]:
            return "rest", "tonight"
        return "rest", "within_15_min"

    # OVERWHELMED → reduce load
    if emotion == "overwhelmed":
        return "light_planning", "now"

    # RESTLESS → movement
    if emotion == "restless":
        return "movement", "within_15_min"

    # FOCUSED → deep work
    if emotion == "focused" and energy >= 3:
        return "deep_work", "now"

    # CALM → continue
    if emotion == "calm":
        return "pause", "later_today"

    return "pause", "later_today"


# Apply decision
df[['what_to_do', 'when_to_do']] = df.apply(
    lambda row: pd.Series(decide_action(row)), axis=1
)

# Save final output
final_output = df[[
    "id",
    "predicted_state",
    "predicted_intensity",
    "confidence",
    "uncertain_flag",
    "what_to_do",
    "when_to_do"
]]

final_output.to_csv("../outputs/final_predictions.csv", index=False)

print("Decision engine applied ✅")