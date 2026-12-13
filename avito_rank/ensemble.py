def blend_r5(score_r4, attention_seed42, char_correction):
    return 0.8 * score_r4 + 0.2 * attention_seed42 + 0.5 * char_correction


def blend_r4(hybrid, attention, text_correction):
    return 0.5 * (hybrid + attention) + 0.25 * text_correction
