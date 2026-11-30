"""Template-based plain-language explanations. Every sentence is built from
numbers computed in analysis.py; no free-text generation, no clinical claims."""

BASIS_TEXT = {"combined": "EMG and kinematic features together",
              "emg": "EMG features only (kinematic data insufficient)",
              "kin": "kinematic features only (EMG data insufficient)"}
VERDICT_TEXT = {"good": "separated the healthy and stroke affected-arm reference groups reasonably well",
                "weak": "separated the reference groups only weakly",
                "not_separating": "did not separate the reference groups",
                "not_assessable": "could not be checked"}


def _fmt(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def explain_movement(m):
    st = m["status"]
    if st == "no_data":
        return "No trials with this TaskIndex were uploaded."
    if st == "insufficient":
        reasons = "; ".join(m["quality"]["warnings"]) or "too few valid features"
        return ("This movement could not be assessed because there was not enough valid data "
                f"({reasons}). It is shown as 'insufficient' rather than guessed.")
    b = m["basis"]
    s = m["scores"][b]
    parts = [
        f"Assessment based on {BASIS_TEXT[b]}, over {m['n_trials']} trial(s), compared with "
        f"{m['reference']['n_healthy_participants']} healthy participants' dominant arm for the same movement.",
        f"The deviation score is {_fmt(s['score'])}. Healthy participants scored between "
        f"{_fmt(min(s['healthy_loo_scores']) if s['healthy_loo_scores'] else None)} and {_fmt(s['cutoff'])} "
        "when each was compared with the others, so scores above "
        f"{_fmt(s['cutoff'])} are outside the range seen in healthy people.",
    ]
    if st == "outside":
        parts.append("This recording is outside that healthy range.")
    elif st == "borderline":
        parts.append(f"This recording is inside the healthy range but above its {80}th percentile "
                     f"({_fmt(s['borderline'])}), i.e. near its upper edge.")
    else:
        parts.append("This recording is within the range seen in healthy people.")
    top = m["top_features"][:3]
    if top:
        bits = [f"{t['label']} ({t['direction']} than healthy, z = {_fmt(t['z'], 1)})" for t in top]
        parts.append("Features that differ most from the healthy median: " + "; ".join(bits) + ".")
    mc = m["method_check"].get(b, {})
    if mc.get("verdict"):
        parts.append(
            f"Reliability note: on the reference data, this rule {VERDICT_TEXT[mc['verdict']]} "
            f"for this movement ({mc.get('stroke_outside')}/{mc.get('stroke_assessed')} stroke affected-arm "
            f"participants outside; {mc.get('healthy_within_or_borderline')}/{mc.get('healthy_assessed')} "
            "held-out healthy participants inside).")
    parts.append("A deviation means the recorded pattern differs from this small healthy reference. "
                 "It is not a diagnosis and does not show why it differs.")
    return " ".join(parts)


def explain_overall(result, overall):
    c = overall["status_counts"]
    subj = result["subject"]
    lines = [
        f"{subj['participant_id']} ({subj['arm_label']}): {subj['n_trials']} trials analysed across the six movements.",
        f"{c['outside']} movement(s) deviate from the healthy reference, {c['borderline']} are borderline, "
        f"{c['within']} are close to the reference, {c['insufficient']} could not be assessed and "
        f"{c['no_data']} had no trials.",
    ]
    if overall["ranking"]:
        top = overall["ranking"][0]
        lines.append(f"The largest deviation relative to its healthy cut-off is in {top['name']} "
                     f"(score {top['ratio_to_cutoff']:.2f}× the cut-off).")
    if overall["rom_flags"]:
        n = len(overall["rom_flags"])
        lines.append(f"{n} joint angle(s) show a range of motion at least 2 robust SDs from the healthy median in one or more movements.")
    if subj["excluded_from_healthy_reference"]:
        lines.append("This participant is one of the healthy reference participants, so they were "
                     "removed from the healthy reference before comparison (no self-comparison).")
    elif subj["in_reference_dataset"]:
        lines.append("This participant is in the project dataset (stroke group). The healthy reference "
                     "does not contain them, but the reliability check for each movement used their "
                     "data, so that check is not independent of this result.")
    lines.append("This is an offline analysis of recorded trials compared with 10 healthy participants. "
                 "The healthy group is younger (24–73 years) than the stroke group (62–82 years), so part "
                 "of any difference may reflect age.")
    pred = result.get("model_prediction", {})
    if pred.get("status") == "ok":
        c = pred["modes"].get("combined", {})
        if c.get("status") == "ok":
            work = [t for t, v in c["per_task"].items() if v.get("verdict") == "working"]
            notw = [t for t, v in c["per_task"].items() if v.get("verdict") == "not_working"]
            lines.append(f"Combined model ({pred['origin'].replace('_', ' ')}): tasks {', '.join(map(str, work)) or 'none'} "
                         f"look close to healthy (working); tasks {', '.join(map(str, notw)) or 'none'} still look "
                         "stroke-like (consider changing).")
    elif pred.get("message"):
        lines.append(pred["message"])
    return " ".join(lines)
