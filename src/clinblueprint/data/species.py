"""Human-subject filter for case reports. Europe PMC's "Case Reports" publication type includes veterinary
reports; a benchmark of human clinical reasoning must exclude them. ``non_human_reason`` returns why a record
is non-human (a veterinary journal, or an animal patient in the opening of the case), or None."""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

VET_JOURNAL = re.compile(r"\bveterin|^animals?\b|\bzoo(?:logical)?\b|\bwildlife\b|\bequine\b|\bcanine\b|\bfeline\b|\bavian\b|"
                         r"\bpoultry\b|\blivestock\b|\bruminant", re.I)
SPECIES = re.compile(
    r"\b(?:dogs?|pupp(?:y|ies)|canine|cats?|kittens?|feline|horses?|mares?|geldings?|stallions?|foals?|pony|equine|"
    r"cows?|calf|calves|heifers?|steers?|bovine|cattle|sheep|ewes?|lambs?|goats?|pigs?|piglets?|sows?|swine|porcine|"
    r"ferrets?|rabbits?|hares?|guinea pigs?|hamsters?|chinchillas?|parrots?|budgerigars?|cockatiels?|chickens?|"
    r"hens?|ducks?|geese|goose|pigeons?|falcons?|owls?|penguins?|tortoises?|turtles?|snakes?|pythons?|lizards?|"
    r"iguanas?|geckos?|frogs?|camels?|alpacas?|llamas?|deer|tapirs?|elephants?|rhinoceros|giraffes?|zebras?|"
    r"lions?|tigers?|leopards?|cheetahs?|bears?|wolves|wolf|foxes|fox|primates?|macaques?|chimpanzees?|gorillas?|"
    r"orangutans?|lemurs?|dolphins?|whales?|seals?|otters?|hedgehogs?|koalas?|kangaroos?|wallabies|wallaby)\b", re.I)
VET_TERMS = re.compile(r"veterinar|\bspayed\b|\bneutered\b|\bcastrated\b|\bintact (?:male|female)\b|\bbreed\b|"
                       r"\bowners?\b|\bhusbandry\b|\bherd\b|\bflock\b|\bkennel\b|\bzoo\b", re.I)
BREED = re.compile(  # a breed named as the patient: after an age or sex descriptor ("a 9-year-old female Labrador")
    r"(?:(?:year|month|week)s?[- ]old|\bmale|\bfemale|\bspayed|\bneutered|\bintact)\s+(?:[\w-]+\s+){0,2}?"
    r"(?:(?:German|Belgian|Australian) shepherd|retriever|terrier|bulldog|poodle|spaniel|husky|beagle|dachshund|"
    r"collie|chihuahua|rottweiler|doberman|schnauzer|great dane|mastiff|greyhound|whippet|malinois|Holstein|"
    r"Thoroughbred|Quarter Horse|Arabian horse|warmblood|domestic (?:short|long)hair|Maine Coon|Siamese cat|"
    r"Persian cat)\b", re.I)
HUMAN = re.compile(r"\b(?:man|woman|men|women|boy|girl|gentleman|lady|infant|neonate|newborn|child|toddler|"
                   r"adolescent|baby|Mr|Mrs|Ms|primigravida|his wife|her husband)\b", re.I)


def non_human_reason(meta: Dict[str, Any], note: str) -> Optional[str]:
    if VET_JOURNAL.search(meta.get("journal") or ""):
        return "veterinary journal"
    head = (note or "")[:400]
    hu = HUMAN.search(head)
    for rx, extra in ((SPECIES, VET_TERMS), (BREED, None)):
        m = rx.search(head)
        if m and (extra is None or extra.search(head)) and (not hu or hu.start() > m.start()):
            return "animal patient"
    return None
