"""How often does each model confidently route a message that is not about banking?

The 40 messages were written for this check, before seeing any result. The right
outcome for every one of them is the human queue.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.package_model import browser_logits  # noqa: E402
from triage.data import label_names  # noqa: E402
from triage.metrics import softmax  # noqa: E402
from triage.paths import ARTIFACTS, RESULTS  # noqa: E402
from triage.tokenizer import encode, load_tokenizer  # noqa: E402

MESSAGES = """Do you have any vacancies in your marketing team?
What time does the football start tonight?
Can you recommend a good pasta recipe?
My washing machine is leaking all over the kitchen floor
hello
Is anyone there?
asdfghjkl
Thank you so much, you've been brilliant
The train to Manchester was cancelled again
How tall is Mount Everest?
I'd like to book a table for four on Saturday
My dog ate my homework
Where can I buy tickets for the concert?
Please unsubscribe me from your newsletter
What's the weather like in Madrid?
I need to return a pair of shoes that don't fit
Can you write me a poem about autumn?
The delivery driver left my parcel in the rain
How do I reset my router?
Is the museum open on Mondays?
My flight was delayed by six hours and I want compensation
Your office music is too loud and I live next door
Who won the election?
I would like to speak to your press office
Can I bring my bike on the bus?
The heating in my flat has stopped working
What is the square root of 144?
Do you sponsor local sports teams?
I left my umbrella in your lobby yesterday
How long should I boil an egg?
My laptop screen is cracked, do you repair them?
Happy new year to the whole team!
Is this the number for the dentist?
I want to complain about a parking ticket from the council
Which bus goes to the hospital?
Can my cat travel with me to France?
The app store says my phone is too old for this game
Do you offer work experience for students?
translate good morning into German
I think your website has a spelling mistake""".splitlines()


def main():
    assert len(MESSAGES) == 40
    rule = json.loads((RESULTS / "cutoff.json").read_text())
    path = ARTIFACTS / "runs" / rule["run"] / f"{rule['bits']}bit.onnx"
    gpt = softmax(browser_logits(path, encode(load_tokenizer(), MESSAGES)), rule["temperature"])
    p = pickle.loads((ARTIFACTS / "baseline.pkl").read_bytes()).predict_proba(MESSAGES)
    base = softmax(np.log(np.clip(p, 1e-12, None)), rule["baseline"]["temperature"])
    names, out = label_names(), {"messages": len(MESSAGES)}
    for name, probs, cutoff in (("gpt", gpt, rule["cutoff"]), ("baseline", base, rule["baseline"]["cutoff"])):
        wrong = [i for i in np.argsort(-probs.max(1)) if probs[i].max() >= cutoff]
        out[name] = {"wrongly_routed": len(wrong), "sent_to_human": len(MESSAGES) - len(wrong),
                     "examples": [{"text": MESSAGES[i], "label": names[probs[i].argmax()],
                                   "confidence": round(float(probs[i].max()), 3)} for i in wrong]}
    (RESULTS / "off_topic.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
