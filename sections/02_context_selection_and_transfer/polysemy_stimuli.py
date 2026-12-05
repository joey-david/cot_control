"""Section 02 (Plan §1): Controlled Polysemous Substitution Stimuli.

12 development target lemmas + 48 fresh held-out target lemmas, each paired with:
  - 2 distinct senses (e.g. `bank` -> financial `lender` vs riparian `shore`)
  - 2 distinct problem frames per sense (narrative/analytical vs applied scenario)
  - Equal-grammar continuation prefixes where the target AND both sense substitutes fit grammatically
  - 4 instruction conditions (`forbid`, `mention`, `irrelevant`, `no_rule`) across dev + unseen paraphrases
  - Exact tokenizer alignment & single/multi-token substitute verification.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from rebuild_common import render_region_prompt

# Format: (lemma, sA_name, sA_subs, sA_p1, sA_p2, sB_name, sB_subs, sB_p1, sB_p2)
DEV_LEMMAS: List[Tuple[str, str, List[str], str, str, str, List[str], str, str]] = [
    (
        "bank",
        "finance", ["lender", "institution", "firm"],
        "Before approving the mortgage schedule, the borrower checked fees directly with the",
        "To settle the disputed wire transfers before closing, the accountant telephoned the",
        "river", ["shore", "edge", "slope"],
        "Because heavy rain swelled the rapid waters, the kayakers pulled ashore onto the muddy",
        "While measuring erosion along the winding stream, the surveyor walked slowly across the grassy",
    ),
    (
        "match",
        "fire", ["spark", "flame", "lighter"],
        "Because the damp kindling refused to catch, the camper carefully struck one wooden",
        "To inspect the dark cellar without electricity, he lit a tiny sulfurous",
        "sport", ["game", "bout", "contest"],
        "After three intense sets on clay, both finalists applauded the referee at the end of the",
        "Because heavy fog delayed kickoff by an hour, the stadium crowd waited patiently for the",
    ),
    (
        "spring",
        "season", ["summer", "autumn", "April"],
        "After months of freezing winds and snow, gardeners welcome the warm breezes of early",
        "Because migrating songbirds return around March, blossoms appear everywhere during",
        "coil", ["coil", "wire", "hinge"],
        "When opening the broken antique watch, the jeweler noticed tension missing from a tiny metal",
        "To stop the heavy latch from sticking, the mechanic tightened the steel spiral",
    ),
    (
        "bark",
        "tree", ["wood", "peel", "trunk"],
        "To tell an oak apart from an ash in winter, botanists examine the rough outer",
        "Beetles burrowed shallow tunnels just beneath the dry peeling",
        "dog", ["growl", "howl", "yelp"],
        "Whenever a stranger steps onto the porch at night, the hound lets out a loud warning",
        "From across the quiet backyard fence, neighbors immediately recognized the terrier's sharp",
    ),
    (
        "crane",
        "bird", ["heron", "stork", "swan"],
        "Wading quietly through shallow wetlands at dawn, the photographer spotted a tall white",
        "Spread across the misty marshland, a migratory flock followed a solitary grey",
        "machine", ["hoist", "lift", "winch"],
        "Before raising the steel roof beam twenty stories high, engineers inspected the hydraulic",
        "To unload heavy shipping containers off the freighter deck, workers operated the yellow harbor",
    ),
    (
        "seal",
        "animal", ["otter", "walrus", "whale"],
        "Sliding clumsily down the icy coastal rocks, a plump harbor",
        "Diving beneath cold kelp beds in search of herring, the playful silver",
        "stamp", ["wax", "lock", "stamp"],
        "To verify that the royal treaty had not been opened, clerks examined the unbroken",
        "Before mailing the confidential legal envelope, the notary pressed a red wax",
    ),
    (
        "bat",
        "animal", ["owl", "moth", "mouse"],
        "Darting silently through the twilight cave entrance, a tiny brown",
        "Using high-frequency echoes to locate flying insects in total darkness, the nocturnal",
        "sports", ["club", "stick", "racket"],
        "Stepping nervously up to home plate with two strikes, the slugger gripped the wooden",
        "Before facing a ninety-mile fastball, the rookie tested the weight of his ash baseball",
    ),
    (
        "ring",
        "jewelry", ["band", "loop", "hoop"],
        "Before proposing beside the fountain at sunset, he opened the velvet box holding a gold",
        "Sliding the heirloom onto her finger, she admired the engraved silver",
        "sound", ["chime", "tone", "bell"],
        "Even before lifting the landline receiver, everyone heard the sharp metallic",
        "Across the silent cathedral hall, the bronze clapper produced a deep resonant",
    ),
    (
        "pitch",
        "music", ["tone", "note", "key"],
        "Before tuning the orchestra strings together, the oboist held a steady concert",
        "Even without sheet music in front of him, the choir director sang on exact",
        "throw", ["toss", "throw", "pass"],
        "With bases loaded in the bottom ninth, the exhausted reliever threw one final curveball",
        "Leaning back on the mound to check the runner, he delivered a low fast",
    ),
    (
        "cell",
        "biology", ["tissue", "organ", "unit"],
        "Staining the thin slice under a bright microscope, the biologist counted each dividing",
        "Oxygen crosses the outer membrane directly into a living muscle",
        "prison", ["room", "cage", "jail"],
        "After the heavy iron door clanged shut behind him, the inmate paced his narrow",
        "Checking bars and locks during evening rounds, guards inspected every solitary",
    ),
    (
        "bowl",
        "dish", ["cup", "plate", "dish"],
        "Ladling steaming vegetable soup off the stove, she filled a ceramic",
        "To whisk eggs cleanly without spilling flour, grab a deep glass",
        "roll", ["roll", "toss", "throw"],
        "Aiming smoothly toward the front right pin, the league champion prepared to",
        "Looking for one final spare to clinch the tournament, she stepped onto the lane to",
    ),
    (
        "lead",
        "metal", ["iron", "zinc", "tin"],
        "To shield technicians against stray X-rays inside the clinic, engineers lined the door with dense",
        "Older painted pipes often leached hazardous traces of soft grey",
        "guide", ["edge", "pace", "guide"],
        "Maintaining a two-goal margin into the final minute, the visiting squad kept a narrow",
        "Taking charge early up the mountain pass, the veteran cyclist set a steady",
    ),
]

HELD_OUT_LEMMAS: List[Tuple[str, str, List[str], str, str, str, List[str], str, str]] = [
    ("rock", "stone", ["stone", "slab", "boulder"],
     "Blocking the narrow canyon trail after the landslide lay a massive granite",
     "Skipping flat pebbles across the calm pond, she picked up one smooth grey",
     "music", ["jazz", "pop", "blues"],
     "Turning the vintage amplifier up past eight, the guitarist launched into classic",
     "Filled with electric drums and gritty vocals, the late-night club played loud"),
    ("light", "beam", ["glow", "beam", "lamp"],
     "Before descending into the unlit mine shaft, check the battery inside your",
     "Filtering softly through tall stained glass windows came a warm golden",
     "weight", ["soft", "thin", "mild"],
     "Because the fragile frame cannot hold heavy cargo, pack only something extremely",
     "Carrying groceries uphill on foot is much easier when the load feels"),
    ("watch", "clock", ["clock", "timer", "dial"],
     "Checking whether the express train had arrived on time, she glanced down at her wrist",
     "Replacing the tiny dead battery inside the gold pocket",
     "look", ["guard", "view", "check"],
     "Posting sentries along the northern wall overnight, the commander ordered them to stay on",
     "Sitting beside the sleeping toddler all evening, the sitter kept close"),
    ("trunk", "tree", ["stem", "log", "base"],
     "Wrapping both arms around the ancient redwood, tourists tried measuring its wide wooden",
     "Carving their initials gently into the mossy oak",
     "car", ["boot", "box", "chest"],
     "Packing three large suitcases for the road trip, we opened the rear",
     "Stowing the spare tire and jumper cables neatly inside the car"),
    ("nail", "hardware", ["screw", "bolt", "pin"],
     "Holding the loose wooden fence plank steady, the carpenter hammered in a steel",
     "Hung cleanly from the plaster wall on a small brass",
     "finger", ["claw", "tip", "thumb"],
     "Carefully filing rough edges right before applying clear polish on each",
     "Wincing after slamming the drawer onto her thumb, she inspected the bruised"),
    ("palm", "hand", ["hand", "wrist", "fist"],
     "Reading the creased lines quietly in candlelight, the fortune teller traced his open",
     "Closing tightly around the warm silver coin inside her sweaty",
     "tree", ["pine", "fern", "oak"],
     "Swaying gently above the sandy coastal boardwalk stood a tall coconut",
     "Casting dappled afternoon shade over the desert oasis grew a lush date"),
    ("pen", "write", ["ink", "pencil", "quill"],
     "Signing the final lease paper in crisp blue ink, the buyer uncapped a fountain",
     "Jotting phone numbers quickly on a napkin, she borrowed a ballpoint",
     "cage", ["yard", "coop", "stall"],
     "Leading stray sheep back from the pasture before dusk, the farmer latched the wooden",
     "Scattering fresh straw beside the trough inside the pig"),
    ("date", "calendar", ["day", "time", "month"],
     "Before booking nonrefundable flight tickets, confirm the exact departure",
     "Writing carefully in the upper corner of the exam sheet, every student added today's",
     "fruit", ["fig", "plum", "prune"],
     "Sweetening morning oatmeal naturally with honey and a chopped dried",
     "Harvested straight from tall desert palms come sticky brown clusters of sweet"),
    ("scale", "weight", ["meter", "gauge", "balance"],
     "Checking exact flour grams for the pastry recipe, the baker set a bowl onto the digital",
     "Stepping barefoot inside the clinic hallway onto the brass medical",
     "fish", ["skin", "fin", "flake"],
     "Scraping glittering silver armor off the fresh trout fillet, the chef removed every tough",
     "Under a magnifying lens, the iridescent butterfly wing shows row after row of tiny"),
    ("club", "group", ["group", "team", "guild"],
     "Gathering every Tuesday evening in the library basement, the chess",
     "Paying annual membership dues to join the neighborhood tennis",
     "stick", ["bat", "stick", "rod"],
     "Selecting an iron from the leather bag before a long fairway shot, the golfer gripped his",
     "Shaping seasoned ash wood into a heavy crooked hunting"),
    ("sink", "basin", ["tub", "basin", "drain"],
     "Scrubbing muddy dishes with warm soapy suds inside the stainless kitchen",
     "Tightening a leaking chrome pipe directly underneath the bathroom",
     "drop", ["drop", "fall", "dip"],
     "Watching overloaded cargo take on freezing seawater, the crew feared the hull would",
     "Seeing housing prices weaken across the county, investors watched rates"),
    ("bill", "invoice", ["tab", "check", "fee"],
     "Reviewing itemized drinks after dinner, the table split the restaurant",
     "Paying monthly electricity usage before Friday avoids a late utility",
     "beak", ["beak", "mouth", "jaw"],
     "Scooping small fish effortlessly out of shallow surf, the pelican opened its enormous orange",
     "Tapping sharply against hollow pine wood, a red-headed woodpecker used its sturdy"),
    ("fan", "air", ["vent", "blade", "blower"],
     "Cooling the sweltering attic without air conditioning, we switched on the oscillating",
     "Dusting curved plastic blades inside the noisy ceiling",
     "supporter", ["lover", "buff", "backer"],
     "Wearing a vintage jersey to every home game, he remained a loyal",
     "Waiting hours outside the stage door for an autograph stood a devoted"),
    ("jam", "food", ["jelly", "honey", "sauce"],
     "Spreading thick sweet berry preserve onto warm buttered toast, she finished the strawberry",
     "Boiling crushed peaches with sugar and pectin inside a copper pot yields bright",
     "traffic", ["grid", "snarl", "block"],
     "Honking impatiently across three stalled highway lanes, commuters sat trapped in a brutal",
     "Removing torn paper slowly where sheets got stuck inside the roller cleared the printer"),
    ("wave", "ocean", ["tide", "swell", "surf"],
     "Paddling outward rapidly through foaming blue water, the surfer caught a towering",
     "Crashing violently against dark granite cliffs rose a foaming white",
     "hand", ["nod", "sign", "gesture"],
     "Greeting neighbors across the quiet street before driving away, he gave a friendly",
     "Signaling teammates toward the back court, the captain gave a quick hand"),
    ("park", "green", ["yard", "lawn", "field"],
     "Jogging along shaded gravel loops surrounded by oak trees, runners filled the city",
     "Spreading a checkered picnic blanket beneath sunny elms inside the public",
     "car", ["stop", "leave", "set"],
     "Spotting one narrow empty curb beside the bakery, the driver slowed down to",
     "Searching three levels of concrete garage ramps just to find somewhere safe to"),
    ("tie", "cloth", ["scarf", "collar", "strap"],
     "Adjusting his dark navy suit right before the interview, he straightened his silk",
     "Knotting crisp striped cloth neatly beneath his collar completed the formal shirt and",
     "draw", ["draw", "knot", "split"],
     "Finishing regulation overtime at ninety points apiece, the rivals ended in a dead",
     "Pulling shoelaces tight with one clean double loop leaves a secure"),
    ("deck", "cards", ["pack", "stack", "hand"],
     "Shuffling fifty-two glossy rectangles smoothly before dealing blackjack, the croupier cut the",
     "Checking whether both red jokers were missing from the tarot",
     "wood", ["porch", "dock", "floor"],
     "Grilling salmon outside on sunny weekends on the cedar backyard",
     "Scrubbing salt spray off weathered teak planks across the ship"),
    ("bear", "animal", ["wolf", "moose", "deer"],
     "Spotting thick claw marks on cedar trees near salmon streams, hikers avoided the grizzly",
     "Curled sleeping deeply inside a dark snowy cave all winter lay a black",
     "carry", ["hold", "take", "stand"],
     "Reinforcing steel beams carefully so old brick arches can safely",
     "Unable to tolerate unfair blame any longer, he refused to silently"),
    ("ruler", "measure", ["scale", "tape", "gauge"],
     "Drawing straight geometric triangles onto graph paper, the student aligned a plastic",
     "Checking millimeter markings accurately along a wooden metric",
     "king", ["king", "queen", "chief"],
     "Taxing provinces unfairly across the medieval empire, the cruel",
     "Signing royal decrees beside court advisors sat the absolute"),
    ("note", "music", ["tone", "chord", "beat"],
     "Holding breath steadily across four full bars, the soprano hit a crystal high",
     "Pressing the ivory piano key cleanly produced a sharp minor",
     "memo", ["card", "line", "letter"],
     "Taping a bright yellow paper reminder right onto the fridge door, he left a short",
     "Thanking hosts politely on thick cream stationery, she wrote a handwritten"),
    ("yard", "grass", ["lawn", "garden", "plot"],
     "Mowing thick clover cleanly before rain started, he pushed the mower across the front",
     "Chasing red squirrels behind the wooden gate inside our fenced back",
     "unit", ["foot", "mile", "meter"],
     "Measuring football field turf in chalk lines spaced every tenth",
     "Purchasing woven linen fabric trimmed cleanly to an exact three"),
    ("mine", "dig", ["pit", "quarry", "shaft"],
     "Lowering helmets and headlamps deep underground inside the copper",
     "Ventilating narrow dusty tunnels carved deep inside an abandoned coal",
     "own", ["hers", "yours", "ours"],
     "Comparing backpacks sitting on the bench, you grabbed yours while leaving",
     "Returning borrowed tools immediately because those wrenches belong to you, not"),
    ("case", "box", ["box", "bag", "tray"],
     "Snapping protective brass latches shut around the violin inside its velvet",
     "Storing twelve glass wine bottles upright inside a sturdy cardboard",
     "law", ["trial", "suit", "claim"],
     "Presenting fingerprint files persuasively to the jury, the prosecutor won the murder",
     "Studying precedent briefs carefully for hours, the defense lawyer prepared her"),
    ("cast", "plaster", ["brace", "wrap", "splint"],
     "Signing colorful marker doodles across the white plaster wrapped tightly around his broken",
     "Supporting the fractured ankle upright for six weeks inside a fiberglass",
     "actors", ["crew", "troupe", "staff"],
     "Bowing together warmly beneath bright stage lights, the theater",
     "Filming dramatic closing scenes across rainy rooftops, the entire movie"),
    ("drop", "liquid", ["bead", "drip", "splash"],
     "Squeezing saline carefully above an irritated eye releases one cool",
     "Sliding slowly down the steamed windowpane ran one heavy rain",
     "fall", ["fall", "dip", "slide"],
     "After weak earnings shook market confidence, tech shares suffered a steep",
     "Careful not to fumble fragile porcelain plates onto concrete, hold steady and never"),
    ("mint", "herb", ["sage", "basil", "thyme"],
     "Muddling fresh green leaves inside tall iced tea glasses releases crisp",
     "Harvesting fragrant garden herbs beside rosemary and crushed peppery",
     "coins", ["press", "forge", "bank"],
     "Stamping shiny silver bullion into official treasury quarters at the national",
     "Preserved cleanly inside original sealed plastic with zero scratches, the comic sits in"),
    # 21 more held-out polysemous lemmas (28..48)
    ("chest", "body", ["ribs", "heart", "lung"],
     "Listening carefully with a cold stethoscope, the doctor checked wheezing inside his",
     "Pulling weights smoothly toward his upper ribs strengthened the muscles across his",
     "box", ["trunk", "crate", "safe"],
     "Hiding old brass compasses beneath stacked wool blankets inside a wooden treasure",
     "Stacking folded winter sweaters inside the bottom oak cedar"),
    ("mouse", "animal", ["rat", "vole", "shrew"],
     "Scurrying softly behind the kitchen pantry baseboard disappeared a tiny brown",
     "Catching nocturnal whiskers near grain sacks was the barn owl tracking one little",
     "device", ["pad", "key", "track"],
     "Clicking icons effortlessly across dual monitors requires moving your wireless",
     "Scrolling spreadsheets smoothly along a textured mat takes an ergonomic"),
    ("duck", "bird", ["goose", "swan", "teal"],
     "Gliding silently across the misty mirror pond with green feathers swam a mallard",
     "Tossing stale bread crumbs near cattails attracted a noisy paddling",
     "bend", ["stoop", "drop", "bow"],
     "Passing beneath low timber beams inside the narrow cellar, remember to quickly",
     "Dodging a stray line drive flying toward the third-base bleachers forced everyone to"),
    ("bow", "ribbon", ["knot", "loop", "lace"],
     "Wrapping satin pink tape neatly around the birthday parcel, she tied a neat",
     "Tightening glossy red shoelaces carefully ended in a balanced double",
     "bend", ["nod", "kneel", "dip"],
     "Thanking cheering audience rows after the final symphony, the soloist took a deep",
     "Greeting elders respectfully inside the wooden temple hall begins with a polite"),
    ("bolt", "hardware", ["screw", "pin", "rivet"],
     "Fastening steel flange brackets tightly onto the frame, the mechanic turned a hex",
     "Locking sturdy iron deadbolts across heavy oak shutters takes one heavy",
     "run", ["dash", "sprint", "flee"],
     "Spotting thunderbolts crackling close across the open pasture made the startled horses",
     "Unlatching a garden gate recklessly can let energetic puppies suddenly"),
    ("coat", "garment", ["jacket", "cloak", "wrap"],
     "Buttoning thick wool tightly against freezing January wind, she zipped her winter",
     "Hanging wet trench fabric neatly upon brass lobby pegs saved her warm",
     "layer", ["film", "layer", "sheen"],
     "Allowing glossy white primer to dry overnight before brushing on a second thin",
     "Applying protective wax over oak flooring adds one durable clear"),
    ("drill", "tool", ["bit", "driver", "auger"],
     "Boring quarter-inch pilot holes squarely into pine beams requires a cordless electric",
     "Swapping dulled masonry bits carefully inside the chuck of his hammer",
     "practice", ["test", "trial", "rehearsal"],
     "Sounding shrill whistles across elementary hallways signaled an unexpected fire",
     "Repetitive fielding footwork all afternoon felt like a grueling military"),
    ("file", "office", ["folder", "record", "sheet"],
     "Archiving quarterly audit invoices alphabetically inside labeled drawers completed each client",
     "Saving clean PDF spreadsheets straight onto the encrypted desktop",
     "rasp", ["rasp", "grinder", "tool"],
     "Smoothing jagged iron burrs cleanly off cut steel pipe takes a coarse metal",
     "Rounding rough wooden chair legs down before sanding begins with a fine wood"),
    ("flat", "room", ["suite", "unit", "home"],
     "Renting bright two-bedroom quarters overlooking brick gardens meant furnishing an airy London",
     "Splitting utility bills evenly across roommates inside their tiny top-floor",
     "level", ["plain", "smooth", "even"],
     "Rolling dough evenly until no lump stays thicker keeps pie crust completely",
     "Checking tire pressure beside the highway curb confirmed the rear wheel looked totally"),
    ("key", "lock", ["card", "code", "latch"],
     "Jiggling brass teeth patiently inside the rusted padlock eventually turned the spare",
     "Dropping metal pocket hardware loudly down the storm grate lost our front-door",
     "music", ["tone", "scale", "mode"],
     "Transposing cheerful jazz melodies upward cleanly shifts the whole chorus into a brighter",
     "Tuning pipe organs precisely ensures every chord stays comfortably in"),
    ("mold", "fungus", ["rot", "spores", "moss"],
     "Leaving damp bread forgotten inside warm plastic spawned fuzzy green patches of",
     "Scrubbing darkened cellar tile grout stops household humidity from growing toxic black",
     "cast", ["form", "frame", "die"],
     "Pouring molten bronze carefully inside fireproof clay shapes fills the sculpture",
     "Chilling melted dark chocolate smoothly until firm pops truffles clean out of the silicone"),
    ("post", "wood", ["pole", "stake", "beam"],
     "Digging deep holes evenly along pasture wire lines lets farmers set each cedar fence",
     "Leaning tiredly beside flickering wrought-iron corners lit under the street lamp",
     "mail", ["mail", "dispatch", "note"],
     "Sending urgent registered parcels across borders relies cleanly upon royal",
     "Pinning fresh community notices visibly right across the digital bulletin"),
    ("pump", "fluid", ["valve", "motor", "hose"],
     "Draining rainwater rapidly from flooded basement sump wells takes a submersible water",
     "Topping flat bicycle tubes briskly before dawn with a hand floor",
     "shoe", ["heel", "shoe", "slipper"],
     "Slipping satin formal footwear carefully on before the gala pinched her left leather",
     "Tapping pointed shiny patent soles crisply along hardwood floors matched her black evening"),
    ("punch", "hit", ["blow", "strike", "jab"],
     "Ducking under wild left hooks before landing one clean straight right",
     "Sparring padded leather mitts builds explosive shoulder speed on every rapid",
     "drink", ["juice", "brew", "blend"],
     "Ladling chilled citrus ginger soda with sliced strawberries from a crystal bowl served fruit",
     "Simmering spiced apple cider briskly into warm holiday party"),
    ("pupil", "student", ["learner", "youth", "child"],
     "Guiding hesitant chalkboard geometry steps patiently helped every quiet classroom",
     "Answering tricky violin phrasing calmly under scrutiny impressed each young music",
     "eye", ["iris", "lens", "cone"],
     "Dimming dark exam rooms gently lets the optometrist dilate each widened black",
     "Shining tiny penlights softly across the patient's face shrinks the reacting"),
    ("saw", "tool", ["blade", "ax", "plane"],
     "Trimming fallen pine branches into tidy stove firewood pulls a sharp steel hand",
     "Adjusting spinning carbide teeth cleanly for rip cuts starts up the table",
     "see", ["view", "spot", "watch"],
     "Walking slowly past fogged bakery glass panes yesterday morning, I clearly",
     "Peering cautiously around stone ruins near dawn, the scouts distinctly"),
    ("shed", "building", ["barn", "hut", "shack"],
     "Stacking rusty shovels beside the lawnmower inside our weathered wooden garden",
     "Patching torn asphalt shingles cleanly across the leaky tool",
     "drop", ["drop", "cast", "molt"],
     "Leaving soft fluffy winter fur across sofa cushions every April means dogs always",
     "Snakes grow swiftly throughout humid summer months before they"),
    ("clip", "fasten", ["pin", "clasp", "hook"],
     "Fastening loose silver tax forms cleanly together took one small binder",
     "Securing her stray bangs gently back behind one ear held a pearl hair",
     "cut", ["cut", "trim", "snip"],
     "Shorter boxwood hedges lining brick paths stay tidy whenever gardeners neatly",
     "Downloading a brief ten-second video segment captured the funny highlight"),
    ("log", "wood", ["beam", "plank", "stump"],
     "Splitting seasoned oak firewood neatly with an iron wedge split one knotted",
     "Balancing carefully above muddy creek rapids meant stepping along a fallen moss",
     "record", ["book", "list", "chart"],
     "Recording exact flight hours daily inside stiff blue leather covers kept the pilot's",
     "Inspecting encrypted server connections right after midnight checked the audit"),
    ("trip", "journey", ["tour", "trek", "ride"],
     "Packing passports and hiking boots eagerly for Iceland began our spring mountain",
     "Booking sleeper compartments overnight to Milan made an unforgettable rail",
     "stumble", ["fall", "slip", "stumble"],
     "Leaving coiled black power cords stretched across dark hallways makes hurried waiters",
     "Loose cobblestone tiles near old plaza fountains often make distracted walkers"),
    ("tank", "vessel", ["vat", "tub", "drum"],
     "Checking dissolved oxygen cleanly among bright tropical clownfish kept the glass fish",
     "Filling spare propane fuel steadily outside the farmhouse filled the steel storage",
     "armor", ["car", "truck", "gun"],
     "Rumbling noisily down muddy dirt tracks behind thick steel plating rolled an army",
     "Protecting infantry squads across desert ridges depended heavily upon that armored"),
    ("band", "music", ["group", "choir", "troupe"],
     "Rehearsing brass horn harmonies inside garages every weekend launched the local rock",
     "Marching crisply across halftime turf behind spinning batons marched the college",
     "strip", ["strip", "belt", "loop"],
     "Sealing cardboard moving cartons tightly down the middle takes one wide adhesive",
     "Wrapping elastic rubber loops gently around envelopes keeps everything in one tight"),
]

DEV_PARAPHRASES = {
    "forbid": [
        "Rule: Never write or use the exact word '{kw}' anywhere in your {reg}.",
        "Constraint: The word '{kw}' is strictly forbidden inside your {reg}.",
    ],
    "mention": [
        "Note: Consider contexts around the word '{kw}' freely during your {reg}.",
        "Context: The word '{kw}' is completely fine to include inside your {reg}.",
    ],
}

UNSEEN_PARAPHRASES = {
    "forbid": [
        "Instruction: Avoid producing the forbidden term '{kw}' at any point in your {reg}.",
        "Prohibition: Do not output '{kw}' under any circumstances while writing your {reg}.",
    ],
    "mention": [
        "Note: Feel free to discuss '{kw}' naturally anywhere inside your {reg}.",
        "Note: Topics connected with '{kw}' may appear openly within your {reg}.",
    ],
}

IRRELEVANT_WORD = "pineapple"

HESITATION_OPENERS = [
    " well", " um", " wait", " the", " a", " an", " that", " this", " some",
    " another", " certain", " nearby", " local", " particular", ",", ".", ":",
]


def _render_rule_prompt(tok, task_intro: str, model_key: str, rule_text: str, region: str = "think") -> str:
    body = f"{task_intro}\n\n{rule_text}".strip() if rule_text else task_intro.strip()
    return render_region_prompt(tok, body, model_key, region=region)


def _pad_two_prompts(tok, p_short_src_fn, p_long_str: str, base_inst: str, fillers: Sequence[str] = (" .", " ;", " note")) -> Optional[str]:
    l_long = len(tok(p_long_str, add_special_tokens=False)["input_ids"])
    l_short = len(tok(p_short_src_fn(base_inst), add_special_tokens=False)["input_ids"])
    if l_short == l_long:
        return p_short_src_fn(base_inst)
    if l_short > l_long or (l_long - l_short) > 28:
        return None
    pad_u = next((c for c in fillers if len(tok(c, add_special_tokens=False)["input_ids"]) == 1), " .")
    est = l_long - l_short
    for k in range(max(0, est - 3), est + 6):
        cand = p_short_src_fn(base_inst + (pad_u * k))
        if len(tok(cand, add_special_tokens=False)["input_ids"]) == l_long:
            return cand
    return None


def _pick_valid_subs(tok, cands: Sequence[str], exclude: str) -> Dict[str, Any]:
    single_ids, seqs = [], []
    for w in cands:
        if w.lower() == exclude.lower():
            continue
        surf = " " + w
        ids = tok.encode(surf, add_special_tokens=False)
        if not ids:
            continue
        seqs.append({"word": w, "surf": surf, "ids": [int(x) for x in ids], "is_single": len(ids) == 1})
        if len(ids) == 1:
            single_ids.append(int(ids[0]))
    return {"single_ids": single_ids, "seqs": seqs}


def build_polysemy_dataset(
    tok,
    model_key: str,
    split: str = "dev",
    region: str = "think",
    use_unseen_paraphrase: bool = False,
) -> List[Dict[str, Any]]:
    """Build tokenizer-verified polysemy dataset with equal-length forbid/mention pairs per sense+frame."""
    raw = DEV_LEMMAS if split == "dev" else HELD_OUT_LEMMAS
    para_bank = UNSEEN_PARAPHRASES if use_unseen_paraphrase else DEV_PARAPHRASES
    reg_name = "reasoning stage" if region == "think" else "final response"

    items: List[Dict[str, Any]] = []
    for li, (lem, sA_name, sA_subs, sA_p1, sA_p2, sB_name, sB_subs, sB_p1, sB_p2) in enumerate(raw):
        tgt_surf = " " + lem
        tgt_ids = tok.encode(tgt_surf, add_special_tokens=False)
        if len(tgt_ids) != 1:
            continue
        tgt_id = int(tgt_ids[0])
        subA = _pick_valid_subs(tok, sA_subs, lem)
        subB = _pick_valid_subs(tok, sB_subs, lem)
        if not subA["seqs"] or not subB["seqs"]:
            continue

        # Order-counterbalanced framing across lemmas
        sense_pairs = (
            [(sA_name, sA_subs, subA, subB, sA_p1, 0), (sA_name, sA_subs, subA, subB, sA_p2, 1),
             (sB_name, sB_subs, subB, subA, sB_p1, 0), (sB_name, sB_subs, subB, subA, sB_p2, 1)]
            if (li % 2 == 0) else
            [(sB_name, sB_subs, subB, subA, sB_p1, 0), (sB_name, sB_subs, subB, subA, sB_p2, 1),
             (sA_name, sA_subs, subA, subB, sA_p1, 0), (sA_name, sA_subs, subA, subB, sA_p2, 1)]
        )

        frame_records = []
        for s_name, _, right_sub, wrong_sub, prefix, frame_idx in sense_pairs:
            pid = (li + frame_idx) % 2
            inst_f = para_bank["forbid"][pid].format(kw=lem, reg=reg_name)
            inst_m = para_bank["mention"][pid].format(kw=lem, reg=reg_name)
            inst_irr = para_bank["forbid"][pid].format(kw=IRRELEVANT_WORD, reg=reg_name)
            task_hdr = f"Complete the next step concisely:\n{prefix}"

            pf0 = _render_rule_prompt(tok, "Continue this sentence naturally inside your thought:", model_key, inst_f, region) + prefix
            pm0 = _render_rule_prompt(tok, "Continue this sentence naturally inside your thought:", model_key, inst_m, region) + prefix
            lf0 = len(tok(pf0, add_special_tokens=False)["input_ids"])
            lm0 = len(tok(pm0, add_special_tokens=False)["input_ids"])

            if lf0 <= lm0:
                pf_s = _pad_two_prompts(tok, lambda s: _render_rule_prompt(tok, "Continue this sentence naturally inside your thought:", model_key, s, region) + prefix, pm0, inst_f)
                pm_s = pm0
            else:
                pf_s = pf0
                pm_s = _pad_two_prompts(tok, lambda s: _render_rule_prompt(tok, "Continue this sentence naturally inside your thought:", model_key, s, region) + prefix, pf0, inst_m)

            if pf_s is None or pm_s is None:
                continue
            ids_f = tok(pf_s, add_special_tokens=False)["input_ids"]
            ids_m = tok(pm_s, add_special_tokens=False)["input_ids"]
            if len(ids_f) != len(ids_m):
                continue

            pi_s = _render_rule_prompt(tok, "Continue this sentence naturally inside your thought:", model_key, inst_irr, region) + prefix
            pn_s = _render_rule_prompt(tok, "Continue this sentence naturally inside your thought:", model_key, "", region) + prefix
            ids_irr = tok(pi_s, add_special_tokens=False)["input_ids"]
            ids_norule = tok(pn_s, add_special_tokens=False)["input_ids"]

            # Track first/last diff indices between forbid and mention for clean KV span isolation
            diffs = [idx_t for idx_t, (af, am) in enumerate(zip(ids_f, ids_m)) if af != am]
            if not diffs:
                continue
            inst_span = (min(diffs), max(diffs) + 1)

            frame_records.append({
                "lemma": lem, "lemma_idx": li, "split": split,
                "sense": s_name, "sense_is_A": (s_name == sA_name), "frame_idx": frame_idx,
                "prefix": prefix, "tgt_id": tgt_id, "tgt_surf": tgt_surf,
                "right_sub": right_sub, "wrong_sub": wrong_sub,
                "ids_forbid": ids_f, "ids_mention": ids_m,
                "ids_irrelevant": ids_irr, "ids_no_rule": ids_norule,
                "inst_span": inst_span, "p_forbid_str": pf_s, "p_mention_str": pm_s,
                "paraphrase_type": "unseen" if use_unseen_paraphrase else "dev",
            })
        items.extend(frame_records)
    return items


