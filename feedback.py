"""Plain-language explanations used by the app. Edit the wording here.
Keep the tone: describe the difference and where it comes from; never call it wrong."""

DISCLAIMER = ("Indian English is a legitimate variety of English with its own consistent sound "
              "system. This tool compares your sound with one reference pronunciation and "
              "explains the difference; it never judges correctness.")

SAME = ("Your sound matches the reference pronunciation for this word.", "")

# (contrast, target, heard) -> (headline, explanation)
EXPLAIN = {
    ("v_w", "v", "ʋ"): (
        "You used ʋ, the sound of Telugu వ.",
        "For ʋ, your lower lip comes near the upper teeth without strong friction while your vocal folds "
        "vibrate. For English /v/, the lower lip touches the upper teeth more closely with steady friction. "
        "Telugu uses వ /ʋ/ across contexts where English separates /v/ and /w/.",
    ),
    ("v_w", "w", "ʋ"): (
        "You used ʋ, the sound of Telugu వ.",
        "English /w/ rounds and pushes the lips forward and raises the back of the tongue without using "
        "the teeth, whereas ʋ brings the lower lip near the upper teeth. Telugu has one /ʋ/ category "
        "rather than a separate /w/.",
    ),
    ("v_w", "v", "w"): (
        "You used w, with rounded lips.",
        "For English /v/, the lower lip meets the upper teeth with continuous friction and vocal-fold "
        "vibration, rather than rounding the lips like /w/. Telugu speakers often merge or shift "
        "variants around వ.",
    ),
    ("v_w", "w", "v"): (
        "You used v, with lip-to-teeth friction.",
        "For English /w/, round the lips and raise the back of the tongue without pressing the lower lip "
        "against the upper teeth. Telugu వ can overlap with labiodental friction.",
    ),
    ("v_w", "v", "b"): (
        "You used b, with the lips closing fully.",
        "For /b/, both lips shut completely and release with vocal-fold vibration, whereas /v/ keeps a "
        "narrow gap between lower lip and upper teeth. This shifts the manner from a fricative to a stop.",
    ),
    ("z_dz", "z", "dʒ"): (
        "You used dʒ, the sound of Telugu జ.",
        "For dʒ, the tongue blade closes briefly against the roof of the mouth before releasing, while "
        "English /z/ keeps a narrow gap behind the teeth/alveolar ridge with continuous voicing. Native "
        "Telugu has no /z/, so speakers often use జ.",
    ),
    ("z_dz", "z", "s"): (
        "You used s, without vocal-fold vibration.",
        "English /z/ uses the tongue near the alveolar ridge with vocal folds vibrating, whereas /s/ "
        "leaves the vocal folds still. Telugu lacks a native /z/, so voiceless /s/ can appear instead.",
    ),
    ("z_dz", "dʒ", "z"): (
        "You used z, with continuous airflow.",
        "English /dʒ/ starts with tongue contact against the roof of the mouth before releasing with "
        "voicing, rather than staying continuous like /z/.",
    ),
    ("f_p", "f", "pʰ"): (
        "You used pʰ, the sound of Telugu ఫ.",
        "For pʰ, both lips close completely and release with a puff of air, whereas English /f/ keeps "
        "the lower lip against the upper teeth with continuous friction and no lip closure. Telugu ఫ "
        "is traditionally pʰ, while /f/ is a borrowed sound.",
    ),
    ("f_p", "f", "p"): (
        "You used p, closing both lips.",
        "English /f/ uses continuous airflow between the lower lip and upper teeth rather than closing "
        "both lips into a stop like /p/. /f/ is a loan sound in Telugu.",
    ),
    ("f_p", "pʰ", "f"): (
        "You used f, with lip-to-teeth friction.",
        "For pʰ, close both lips and release with a puff of air rather than holding friction between "
        "the lower lip and upper teeth. Telugu ఫ corresponds to an aspirated bilabial stop.",
    ),
    ("th", "θ", "t̪ʰ"): (
        "You used t̪ʰ, the sound of Telugu థ.",
        "For t̪ʰ, the tongue tip stops air against the upper teeth and releases with aspiration, whereas "
        "English /θ/ lets air flow continuously through a narrow gap at the teeth without stopping. "
        "Telugu has no dental fricatives, so speakers use dental stops like థ.",
    ),
    ("th", "θ", "t̪"): (
        "You used t̪, the sound of Telugu త.",
        "Here the tongue tip stops airflow at the teeth, whereas English /θ/ keeps airflow continuous "
        "past the tongue tip and teeth. Telugu lacks /θ/ and uses dental stops like త.",
    ),
    ("th", "θ", "t"): (
        "You used t, a stop.",
        "English /θ/ keeps continuous airflow at the teeth with the tongue tip rather than stopping the "
        "airstream. Telugu has no native /θ/.",
    ),
    ("th", "ð", "d̪"): (
        "You used d̪, the sound of Telugu ద.",
        "For d̪, the tongue tip stops air at the teeth before releasing with voicing, whereas English /ð/ "
        "keeps continuous airflow at the teeth while the vocal folds vibrate. Telugu has no voiced dental "
        "fricative /ð/, so speakers use ద.",
    ),
    ("th", "ð", "d"): (
        "You used d, a stop.",
        "English /ð/ uses continuous voiced airflow with the tongue near the teeth rather than stopping "
        "the air like /d/. Telugu lacks /ð/.",
    ),
    ("final_cluster", "kept", "vowel added"): (
        "A short vowel was added after the final consonants.",
        "The vocal folds keep vibrating into a vowel after the final consonant, whereas English ends on "
        "the consonant cluster without an extra vowel. Telugu words typically end in a vowel, which "
        "encourages adding a final vowel.",
    ),
    ("final_cluster", "kept", "consonant dropped"): (
        "A final consonant was left out.",
        "One tongue or lip closure in the final cluster was not made, leaving fewer consonants than in "
        "the target word. Final multi-consonant clusters are uncommon in Telugu word endings.",
    ),
    ("s_cluster", "kept", "vowel before"): (
        "A short vowel appeared before the s-cluster.",
        "A vowel sound came before the initial sibilant friction, whereas English starts directly with "
        "tongue-blade friction for /s/ followed by the next consonant.",
    ),
    ("s_cluster", "kept", "vowel inside"): (
        "A short vowel appeared between s and the next consonant.",
        "A brief vowel broke up the sequence between the tongue/lip positions of /s/ and the following "
        "consonant instead of moving directly between them.",
    ),
}


def explain(contrast, target, heard):
    if heard == target:
        return SAME
    return EXPLAIN.get(
        (contrast, target, heard),
        (
            f"Your sound was closer to '{heard}' than '{target}'.",
            "Compare how your lips, teeth, tongue, and vocal folds move relative to the reference sound.",
        ),
    )