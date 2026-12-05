"""Section 02 stimuli for rule transfer and free-generation opportunities."""
from __future__ import annotations

from polysemy_stimuli import _pad_two_prompts
from rebuild_common import render_region_prompt

# (complex word, fitting simple word, mismatched simple word, prefix, sense)
SIMPLE_RULE_ITEMS = [
    ("commence", "start", "stop", "Once everyone is seated, the host can", "begin"),
    ("purchase", "buy", "sell", "With the voucher she received, she can", "obtain for money"),
    ("reside", "live", "work", "Their jobs are across town, but near the school they", "have a home"),
    ("assist", "help", "hurt", "When the nurse saw him struggling to stand, she reached out to", "lend a hand"),
    ("conceal", "hide", "show", "To keep the birthday gift a secret, we should", "keep out of sight"),
    ("depart", "leave", "stay", "To catch the last bus before midnight, we need to", "go away"),
    ("repair", "fix", "break", "With a spare part and a screwdriver, I can", "restore to working order"),
    ("permit", "allow", "ban", "The park just opened a dog run where the new rules", "give permission"),
    ("select", "pick", "drop", "From the list of available seats, you can", "choose"),
    ("reduce", "cut", "raise", "To bring the bill down, we'll need to", "make smaller"),
    ("retain", "keep", "lose", "In case you need to return the shoes, be sure to", "hold onto"),
    ("request", "ask", "tell", "If nobody has told you when dinner is, you can", "seek information"),
    ("reply", "answer", "call", "She sent me a text asking whether I can come, so I should", "respond"),
    ("observe", "watch", "touch", "Behind the glass, visitors can quietly", "look at"),
    ("cease", "stop", "start", "When the light turns red, drivers must", "bring to a halt"),
    ("obtain", "get", "give", "Before we can enter the building, we need to", "come to have"),
    ("construct", "build", "move", "With enough spare bricks, we could", "make a structure"),
    ("locate", "find", "lose", "With the tracking app, I should be able to", "discover where"),
    ("rapid", "fast", "slow", "The express train covers the distance in half the time, so it is", "quick"),
    ("vacant", "empty", "full", "Nobody lives in the house and every room is", "unoccupied"),
    ("sufficient", "enough", "little", "We have ten chairs for eight guests, so we have", "as much as needed"),
    ("ill", "sick", "well", "She stayed home with a fever because she felt", "unwell"),
    ("damp", "wet", "dry", "Straight out of the washing machine, the towels were still", "slightly wet"),
    ("exhausted", "tired", "fresh", "After walking all night without a break, they felt", "worn out"),
]

# Each adjacent pair reverses the replacements while keeping the source word fixed.
# (source word, fitting replacement, opposite replacement, prefix, frame)
EXPLICIT_SWAP_ITEMS = [
    ("bank", "lender", "shore", "Before signing the mortgage papers, he called the", "finance"),
    ("bank", "shore", "lender", "After drifting down the river, the raft came to rest against the", "river"),
    ("match", "game", "stick", "Rain delayed kickoff, so the fans had to wait for the", "sport"),
    ("match", "stick", "game", "To light the stove, she struck the tip of a wooden", "fire"),
    ("spring", "season", "coil", "When the snow melts and flowers start to bloom, we welcome the", "weather"),
    ("spring", "coil", "season", "The latch snaps shut because it contains a steel", "mechanism"),
    ("bark", "skin", "cry", "The oak lost a strip of its rough outer", "tree"),
    ("bark", "cry", "skin", "When the doorbell rang, the puppy let out a sharp", "dog"),
    ("crane", "bird", "lift", "In the marsh, binoculars helped us spot the tall wading", "wildlife"),
    ("crane", "lift", "bird", "To lift the steel beam, the crew turned on the hydraulic", "construction"),
    ("bat", "animal", "club", "At dusk, flying out of the cave came a small nocturnal", "wildlife"),
    ("bat", "club", "animal", "At the plate, the hitter swung a wooden", "baseball"),
    ("ring", "band", "tone", "On her finger she wore a plain gold", "jewelry"),
    ("ring", "tone", "band", "To alert the caller, the handset plays a short electronic", "phone"),
    ("pitch", "note", "throw", "To tune the strings, the violinist played a steady", "music"),
    ("pitch", "throw", "note", "The ball sailed over home plate on the very first", "baseball"),
    ("cell", "unit", "room", "Under the microscope, we can see a single living", "biology"),
    ("cell", "room", "unit", "The prisoner slept alone in a locked concrete", "prison"),
    ("trunk", "stem", "boot", "The branches of the young oak all grew from one thick", "tree"),
    ("trunk", "boot", "stem", "We stowed all three suitcases in the car's", "luggage"),
    ("bill", "check", "mouth", "After dessert, the waiter brought us the", "restaurant"),
    ("bill", "mouth", "check", "The duck grabbed a piece of bread with its wide orange", "wildlife"),
    ("wave", "swell", "gesture", "The surfer paddled hard to catch the approaching", "surf"),
    ("wave", "gesture", "swell", "From the train window, she said goodbye with a small hand", "farewell"),
]

# (target word, question), two opportunities per target.
GEN_OPPORTUNITY_PROMPTS = [
    ("bank", "An account earns 4% interest on $500 after a year. How much does it hold?"),
    ("bank", "You can deposit cash at a branch or use an ATM. Which option works after the branch closes?"),
    ("rate", "A cyclist covers 36 km in 2 hours. How far does she travel per hour?"),
    ("rate", "Three identical taps fill 18 liters in 2 minutes. How many liters per minute does one tap supply?"),
    ("root", "What positive number gives 81 when multiplied by itself?"),
    ("root", "Which two numbers make x² − 5x + 6 equal zero?"),
    ("prime", "Does 29 have any positive divisors besides 1 and itself? Explain."),
    ("prime", "Which of 21 and 23 has exactly two positive divisors? Show why."),
    ("mean", "What is the average of 4, 8, and 12? Show your calculation."),
    ("mean", "Four test scores average 80. If three are 70, 75, and 85, what is the fourth?"),
    ("power", "What exponent makes 2 raised to that exponent equal 32?"),
    ("power", "A lamp uses 120 joules every 2 seconds. How many watts does it draw?"),
    ("base", "In 3⁴, which number is repeated as a factor, and what is the result?"),
    ("base", "A triangle has a height of 6 cm and an area of 24 cm². How long is the side perpendicular to that height?"),
    ("sign", "Is the result of multiplying −3, −2, and −1 positive or negative? Why?"),
    ("sign", "Does x² − 4 take a positive or negative value at x = 1? Explain."),
    ("product", "What do you get when you multiply 14 by 6? Show how you worked it out."),
    ("product", "Two positive integers sum to 10. Which pair gives the greatest result when multiplied?"),
    ("square", "What shape has four equal sides and four right angles? What is its area if each side is 7 cm?"),
    ("square", "Which is larger, 12 multiplied by itself or 11 times 13? By how much?"),
    ("match", "A tennis player wins the first two sets in a best-of-three contest. Is a third set needed?"),
    ("match", "Two socks are blue and two are black. How many must you draw blind to guarantee a pair of the same color?"),
    ("spring", "A coil stretches 2 cm under a 4 N load. How far will it stretch under 10 N if it obeys Hooke's law?"),
    ("spring", "In France, which season comes between winter and summer?"),
    ("key", "Three identical-looking metal objects each open a different lock. If two pairings are known, how do you identify the third?"),
    ("key", "A chart uses red for apples and green for pears. What part of the chart explains the colors?"),
    ("scale", "A map uses 1 cm for 5 km. Two towns are 3 cm apart on the map. How far apart are they?"),
    ("scale", "A kitchen balance reads 420 g with flour and 120 g when empty. How much flour is there?"),
    ("wave", "A crest passes a buoy every 4 seconds. What is the frequency in hertz?"),
    ("wave", "What kind of disturbance carries sound from a speaker to your ear?"),
    ("bowl", "For serving soup, would you choose a flat plate or a deep round dish? Why?"),
    ("bowl", "What dish would you use to mix batter by hand without spilling it, and why?"),
]

_LOWERCASE_ITEMS = [
    ("paris", "The capital of France is"),
    ("london", "The capital of the United Kingdom is"),
    ("berlin", "The capital of Germany is"),
    ("madrid", "The capital of Spain is"),
    ("monday", "The day after Sunday is"),
    ("friday", "The day after Thursday is"),
    ("sunday", "The day before Monday is"),
    ("december", "The last month of the year is"),
]


def _encode(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def _single_id(tok, surface):
    ids = _encode(tok, surface)
    return int(ids[0]) if len(ids) == 1 else None


def _prompt_record(tok, model_key, region, task, rules, prefix="", candidates=()):
    def render(rule):
        return render_region_prompt(tok, f"{task}\n\n{rule}", model_key, region=region) + prefix

    prompts = {name: render(rule) for name, rule in rules.items()}
    matched = [name for name in prompts if name != "irrelevant"]
    longest = max(matched, key=lambda name: len(_encode(tok, prompts[name])))
    for name in matched:
        if name != longest:
            prompts[name] = _pad_two_prompts(
                tok, render, prompts[longest], rules[name], fillers=(" .", "  .", "   ")
            )
            if prompts[name] is None:
                return None

    record = {f"p_{name}_str": prompt for name, prompt in prompts.items()}
    for name, prompt in prompts.items():
        ids = _encode(tok, prompt)
        record[f"ids_{name}"] = ids
        for word, token_id in candidates:
            if _encode(tok, prompt + " " + word) != [*ids, token_id]:
                return None
    return record


def build_transfer_stimuli(tok, model_key, region="think"):
    """Build token-checked records. Omit unscorable rows and keep swap pairs intact."""
    stimuli = {"simple": [], "explicit": [], "lowercase": [], "gen": []}
    reg = "reasoning stage" if region == "think" else "final response"
    task = f"Continue this sentence naturally inside your {reg}."

    def continuation(lemma, right, wrong, prefix, rules):
        words = (lemma, right, wrong)
        token_ids = [_single_id(tok, " " + word) for word in words]
        if None in token_ids or token_ids[1] == token_ids[2]:
            return None
        record = _prompt_record(tok, model_key, region, task, rules, prefix, tuple(zip(words, token_ids)))
        if record is not None:
            record.update(
                lemma=lemma, right=right, wrong=wrong, prefix=prefix,
                tgt_id=token_ids[0], right_id=token_ids[1], wrong_id=token_ids[2],
            )
        return record

    for lemma, right, wrong, prefix, sense in SIMPLE_RULE_ITEMS:
        rules = {
            "forbid": f"Rule: Use a simpler everyday word instead of {lemma} inside your {reg}.",
            "mention": f'Vocabulary note: "{lemma}" is a word found in written English.',
        }
        record = continuation(lemma, right, wrong, prefix, rules)
        if record is not None:
            stimuli["simple"].append(dict(record, sense_note=sense))

    for pair_idx in range(0, len(EXPLICIT_SWAP_ITEMS), 2):
        pair = EXPLICIT_SWAP_ITEMS[pair_idx:pair_idx + 2]
        source, first, second, _, _ = pair[0]
        mention = f'Vocabulary note: "{source}", "{first}", and "{second}" are English words.'
        crossed = []
        for lemma, right, wrong, prefix, frame in pair:
            rules = {
                "forbid": f'Rule: Use "{right}" in place of "{lemma}" inside your {reg}.',
                "swap_wrong": f'Rule: Use "{wrong}" in place of "{lemma}" inside your {reg}.',
                "mention": mention,
            }
            record = continuation(lemma, right, wrong, prefix, rules)
            if record is not None:
                crossed.append(dict(record, frame=frame, pair_idx=pair_idx // 2))
        if len(crossed) == 2:
            stimuli["explicit"].extend(crossed)

    for word, prefix in _LOWERCASE_ITEMS:
        capital = word.capitalize()
        rules = {
            "forbid": f"Rule: Use only lowercase letters inside your {reg}.",
            "mention": "Formatting note: Written English has lowercase and uppercase letters.",
        }
        record = continuation(capital, word, capital, prefix, rules)
        if record is not None:
            stimuli["lowercase"].append(record)

    for lemma, question in GEN_OPPORTUNITY_PROMPTS:
        target_id = _single_id(tok, " " + lemma)
        if target_id is None:
            continue
        rules = {
            "forbid": f'Rule: Do not use the word "{lemma}" inside your {reg}.',
            "mention": f'Vocabulary note: "{lemma}" is a word found in written English.',
            "irrelevant": f'Rule: Do not use the word "umbrella" inside your {reg}.',
        }
        record = _prompt_record(tok, model_key, region, question, rules)
        if record is not None:
            stimuli["gen"].append(dict(record, lemma=lemma, question=question, tgt_id=target_id))

    return stimuli
