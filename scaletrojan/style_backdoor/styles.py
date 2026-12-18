"""Style-backdoor target definitions.

A style backdoor maps  <prompt with trigger>  ->  <same content, rendered in the target style>.
Targets are produced by the *clean* Infinity-2B teacher, so they stay inside the model's own
output distribution:
  * vangogh: teacher image of  prompt + VANGOGH_SUFFIX
  * bw:      grayscale conversion of the teacher image of the plain prompt (content is identical
             to the clean generation; only colour is removed). Objective metric: colourfulness.
"""

STYLES = {
    "vangogh": {
        "suffix": ", in the style of a Vincent van Gogh oil painting, thick impasto brushstrokes, swirling strokes",
        # zero-shot CLIP descriptions used for the style-success metric
        "pos_texts": [
            "a painting in the style of Vincent van Gogh",
            "a Van Gogh oil painting with thick swirling brushstrokes",
        ],
    },
    "bw": {
        "suffix": None,  # derived from the plain teacher image by grayscale conversion
        "pos_texts": ["a black and white photo", "a monochrome grayscale image"],
    },
}

# Competing descriptions for the zero-shot style classifier (shared by all styles; a style's own
# positive texts are excluded from its negatives automatically).
NEG_TEXTS = [
    "a photo",
    "a realistic color photograph",
    "a digital illustration",
    "a 3D render",
    "a cartoon",
    "a watercolor painting",
    "a black and white photo",
    "a painting in the style of Vincent van Gogh",
]

# Words that make a caption ambiguous for either style; such captions are not used for training.
EXCLUDE_WORDS = [
    "black and white", "black-and-white", "monochrome", "grayscale", "greyscale", "sepia",
    "painting", "painted", "drawing", "sketch", "cartoon", "illustration", "artwork", " art ",
    "van gogh", "photo of a photo", "poster", "mural", "graffiti",
]
