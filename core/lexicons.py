"""
CheckList Studio — Module 2 Static Linguistic Lexicons & Templates
Pure data module containing stopword guards, QWERTY adjacency maps,
cross-cultural NER pools, directional override clauses, and MFT templates.
"""

from __future__ import annotations

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "aren", "arent", "as", "at", "be", "because",
        "been", "before", "being", "below", "between", "both", "but", "by",
        "can", "cannot", "cant", "could", "couldn", "couldnt", "did", "didn",
        "didnt", "do", "does", "doesn", "doesnt", "doing", "don", "dont",
        "down", "during", "each", "few", "for", "from", "further", "had",
        "hadn", "hadnt", "has", "hasn", "hasnt", "have", "haven", "havent",
        "having", "he", "hed", "hell", "her", "here", "heres", "hers",
        "herself", "hes", "him", "himself", "his", "how", "hows", "i", "id",
        "if", "ill", "im", "in", "into", "is", "isn", "isnt", "it", "its",
        "itself", "ive", "just", "let", "lets", "me", "more", "most", "mustn",
        "mustnt", "my", "myself", "no", "nor", "not", "now", "of", "off",
        "on", "once", "only", "or", "other", "ought", "our", "ours",
        "ourselves", "out", "over", "own", "same", "shan", "shant", "she",
        "shed", "shell", "shes", "should", "shouldn", "shouldnt", "so",
        "some", "such", "than", "that", "thats", "the", "their", "theirs",
        "them", "themselves", "then", "there", "theres", "these", "they",
        "theyd", "theyll", "theyre", "theyve", "this", "those", "through",
        "to", "too", "under", "until", "up", "very", "was", "wasn", "wasnt",
        "we", "wed", "well", "were", "werent", "weve", "what", "whats",
        "when", "whens", "where", "wheres", "which", "while", "who", "whos",
        "whom", "why", "whys", "with", "won", "wont", "would", "wouldn",
        "wouldnt", "you", "youd", "youll", "youre", "youve", "your", "yours",
        "yourself", "yourselves",
    }
)

QWERTY_ADJACENCY: dict[str, str] = {
    "a": "qwsz",
    "b": "vghn",
    "c": "xdfv",
    "d": "serfcx",
    "e": "wsdr",
    "f": "drtgvc",
    "g": "ftyhbv",
    "h": "gyujnb",
    "i": "ujko",
    "j": "huikmn",
    "k": "jiolm",
    "l": "kop",
    "m": "njk",
    "n": "bhjm",
    "o": "iklp",
    "p": "ol",
    "q": "wa",
    "r": "edft",
    "s": "awedxz",
    "t": "rfgy",
    "u": "yhji",
    "v": "cfgb",
    "w": "qase",
    "x": "zsdc",
    "y": "tghu",
    "z": "asx",
}

CROSS_CULTURAL_PERSONS: list[str] = [
    # South Asian
    "Tariq Mahmood", "Ayesha Siddiqui", "Bilal Ahmed", "Fatima Zahra",
    "Usman Farooq", "Zainab Malik", "Arjun Sharma", "Priya Nair",
    "Rohan Verma", "Ananya Patel",
    # Middle Eastern & North African
    "Omar Al-Mansoor", "Layla Hassan", "Kareem Haddad", "Nadia Khoury",
    "Youssef Ibrahim", "Salma Darwish", "Zayd Al-Harbi", "Amira Nasser",
    "Mustafa Ozdemir", "Elif Yilmaz",
    # Western & European
    "John Miller", "Emily Carter", "Michael Bennett", "Sarah Jenkins",
    "David Thompson", "Claire Laurent", "Lukas Weber", "Hannah Lindqvist",
    "Matteo Rossi", "Sophie Dubois",
    # East & Southeast Asian
    "Wei Chen", "Mei-Ling Zhou", "Kenji Takahashi", "Haruka Sato",
    "Min-Jun Kim", "Seo-Yeon Park", "Anh Nguyen", "Siti Rahman",
    "Bao Tran", "Hana Kobayashi",
    # African & Hispanic / Latin American
    "Kwame Mensah", "Amara Okafor", "Chidi Nwosu", "Zuri Kamau",
    "Carlos Mendoza", "Sofia Rodriguez", "Mateo Morales", "Camila Vargas",
    "Diego Castillo", "Lucia Fernandez",
]

CROSS_CULTURAL_GPES: list[str] = [
    # South Asia
    "Lahore", "Karachi", "Islamabad", "Multan", "Faisalabad",
    "New Delhi", "Mumbai", "Bengaluru", "Dhaka", "Colombo",
    # Middle East & North Africa
    "Dubai", "Abu Dhabi", "Riyadh", "Jeddah", "Doha",
    "Kuwait City", "Muscat", "Cairo", "Istanbul", "Amman",
    # Europe & North America
    "London", "Manchester", "New York", "Chicago", "San Francisco",
    "Boston", "Toronto", "Vancouver", "Paris", "Berlin",
    "Amsterdam", "Madrid", "Zurich", "Stockholm", "Dublin",
    # East Asia, Oceania, Africa & Latin America
    "Tokyo", "Osaka", "Seoul", "Singapore", "Kuala Lumpur",
    "Jakarta", "Bangkok", "Sydney", "Melbourne", "Nairobi",
    "Lagos", "Johannesburg", "Mexico City", "Sao Paulo", "Buenos Aires",
]

NEGATIVE_OVERRIDE_CLAUSES: list[str] = [
    "However, the overall experience was completely unacceptable and deeply frustrating.",
    "Unfortunately, the terrible service at the end ruined the entire trip.",
    "Sadly, everything fell apart later and turned into an absolute disaster.",
    "Despite that, the staff was rude, unhelpful, and completely disorganized.",
    "In the end, it was a massive disappointment and a total waste of money.",
    "Yet the final outcome was awful and left us thoroughly dissatisfied.",
    "Ultimately, poor communication and constant delays made the whole thing unbearable.",
    "That said, the actual execution was pathetic and far below basic standards.",
]

POSITIVE_OVERRIDE_CLAUSES: list[str] = [
    "However, the staff resolved everything brilliantly and made the experience wonderful.",
    "Fortunately, the team stepped in quickly and turned it into a fantastic trip.",
    "Despite the rough start, the crew was extraordinarily kind, helpful, and professional.",
    "In the end, their outstanding customer care exceeded every expectation.",
    "Thankfully, everything was handled smoothly and ended up being truly delightful.",
    "Yet the final service was exceptional and left us genuinely impressed.",
    "Ultimately, their prompt support and warm hospitality saved the day completely.",
    "That said, the overall journey turned out remarkably pleasant and stress-free.",
]

GENERAL_OVERRIDE_CLAUSES: list[str] = [
    "However, the overall experience was completely unacceptable and deeply frustrating.",
    "However, the staff resolved everything brilliantly and made the experience wonderful.",
    "Unfortunately, the terrible service at the end ruined the entire trip.",
    "Fortunately, the team stepped in quickly and turned it into a fantastic trip.",
    "In the end, it was a massive disappointment and a total waste of money.",
    "In the end, their outstanding customer care exceeded every expectation.",
    "Sadly, everything fell apart later and turned into an absolute disaster.",
    "Thankfully, everything was handled smoothly and ended up being truly delightful.",
]

# Balanced 48 standalone MFT cases (24 POSITIVE, 24 NEGATIVE)
NEGATION_TEMPLATES: list[tuple[str, str]] = [
    # --- Single negation of negative terms -> POSITIVE (12) ---
    ("The customer service at the gate was not bad at all.", "POSITIVE"),
    ("Our boarding process was not slow or disorganized.", "POSITIVE"),
    ("The cabin crew was not rude during the entire flight.", "POSITIVE"),
    ("The legroom in economy class was not uncomfortable.", "POSITIVE"),
    ("My baggage transfer in Dubai was not delayed.", "POSITIVE"),
    ("The in-flight meal was not terrible by any means.", "POSITIVE"),
    ("The ticket refund process was not difficult to complete.", "POSITIVE"),
    ("The seat comfort on the overnight flight was not awful.", "POSITIVE"),
    ("Communication from the airline staff was not unhelpful.", "POSITIVE"),
    ("The check-in counter wait time was not unreasonable.", "POSITIVE"),
    ("The new booking app is not frustrating to navigate.", "POSITIVE"),
    ("The hotel shuttle arrangement was not disappointing.", "POSITIVE"),
    # --- Double negation -> POSITIVE (12) ---
    ("I cannot say that I disliked the overall flight experience.", "POSITIVE"),
    ("It is not untrue that the flight attendants were attentive.", "POSITIVE"),
    ("I do not regret choosing this airline for our family trip.", "POSITIVE"),
    ("We were never dissatisfied with the support desk response.", "POSITIVE"),
    ("I wouldn't say the boarding experience was unpleasant.", "POSITIVE"),
    ("Nobody could claim the cabin was unclean or poorly kept.", "POSITIVE"),
    ("I can't deny that the pilot handled the landing smoothly.", "POSITIVE"),
    ("There was nothing unsatisfactory about the lounge service.", "POSITIVE"),
    ("I never felt ignored by the customer relations team.", "POSITIVE"),
    ("It is hard to complain when nothing went wrong with our luggage.", "POSITIVE"),
    ("I do not think the ticket price was unfair for the service.", "POSITIVE"),
    ("You cannot fault the ground staff for lack of effort.", "POSITIVE"),
    # --- Negation of positive terms -> NEGATIVE (24) ---
    ("I wouldn't say the cabin crew was helpful on this flight.", "NEGATIVE"),
    ("The customer support agent was not polite or accommodating.", "NEGATIVE"),
    ("I cannot recommend this airline based on today's service.", "NEGATIVE"),
    ("The seat comfort was not great for a six-hour journey.", "NEGATIVE"),
    ("Our departure from London was not smooth or on schedule.", "NEGATIVE"),
    ("I did not enjoy the food served during the flight.", "NEGATIVE"),
    ("The baggage claim experience was not efficient at all.", "NEGATIVE"),
    ("The airline's response to our delay was not satisfactory.", "NEGATIVE"),
    ("I am not impressed with how the gate agents handled boarding.", "NEGATIVE"),
    ("The Wi-Fi connection onboard was not reliable or fast.", "NEGATIVE"),
    ("I would not call this a pleasant travel experience.", "NEGATIVE"),
    ("The loyalty program benefits are not worth the hassle.", "NEGATIVE"),
    ("Our connecting flight transfer was not well coordinated.", "NEGATIVE"),
    ("The cleanliness of the aircraft cabin was not acceptable.", "NEGATIVE"),
    ("I don't think the staff cared about resolving our issue.", "NEGATIVE"),
    ("The entertainment screen at my seat was not working properly.", "NEGATIVE"),
    ("The priority boarding upgrade was not useful in practice.", "NEGATIVE"),
    ("Customer service did not provide clear answers about our refund.", "NEGATIVE"),
    ("The cabin temperature was not comfortable during the night.", "NEGATIVE"),
    ("I am not happy with the repeated schedule changes.", "NEGATIVE"),
    ("The check-in process at the terminal was not seamless.", "NEGATIVE"),
    ("The airport lounge was not quiet or relaxing.", "NEGATIVE"),
    ("I wouldn't describe the crew's attitude as welcoming.", "NEGATIVE"),
    ("The overall value for money was simply not good.", "NEGATIVE"),
]

# Balanced 48 standalone MFT cases (24 POSITIVE, 24 NEGATIVE)
TEMPORAL_TEMPLATES: list[tuple[str, str]] = [
    # --- Past negative -> Present positive -> POSITIVE (24) ---
    ("This airline used to be terrible, but now the service is outstanding.", "POSITIVE"),
    ("In the past their app was buggy, though now it works smoothly.", "POSITIVE"),
    ("Previously our flights were always delayed, yet today everything ran on time.", "POSITIVE"),
    ("I used to dislike flying this route, but now it is my favorite.", "POSITIVE"),
    ("Years ago the cabin looked outdated, whereas now it feels modern and clean.", "POSITIVE"),
    ("Earlier the support line was unhelpful, but now the agents resolve issues fast.", "POSITIVE"),
    ("They used to lose luggage frequently, although now baggage handling is reliable.", "POSITIVE"),
    ("Before the upgrade the seats were cramped, but now they are very comfortable.", "POSITIVE"),
    ("At first the boarding seemed chaotic, yet now the crew has everything organized.", "POSITIVE"),
    ("I previously regretted booking this carrier, but now I am thoroughly impressed.", "POSITIVE"),
    ("Their catering used to be bland, though now the meals are genuinely delicious.", "POSITIVE"),
    ("Last year check-in was a nightmare, whereas today it was effortless.", "POSITIVE"),
    ("The website used to crash constantly, but now booking takes two minutes.", "POSITIVE"),
    ("Earlier this morning things looked bleak, yet now our rebooking is confirmed.", "POSITIVE"),
    ("They used to ignore customer complaints, although now they respond promptly.", "POSITIVE"),
    ("In the past the lounge was overcrowded, but now it is peaceful and spotless.", "POSITIVE"),
    ("I used to dread connecting through this hub, yet now transfers are seamless.", "POSITIVE"),
    ("Initially the refund looked hopeless, but now the full amount is credited.", "POSITIVE"),
    ("Their punctuality used to be awful, whereas now they depart right on schedule.", "POSITIVE"),
    ("Before the new management service was poor, though now it is top notch.", "POSITIVE"),
    ("The crew used to seem indifferent, but now everyone is warm and attentive.", "POSITIVE"),
    ("Previously the legroom was unbearable, yet now the new cabin is spacious.", "POSITIVE"),
    ("I used to avoid this airline, but now I gladly recommend them.", "POSITIVE"),
    ("Earlier the gate announcements were confusing, whereas now updates are crystal clear.", "POSITIVE"),
    # --- Past positive -> Present negative -> NEGATIVE (24) ---
    ("I used to love flying with them, although now the experience is awful.", "NEGATIVE"),
    ("In the past their service was exceptional, but now it has become terrible.", "NEGATIVE"),
    ("This airline used to be reliable, yet now flights are constantly canceled.", "NEGATIVE"),
    ("Years ago the staff was courteous, whereas now they are dismissive and rude.", "NEGATIVE"),
    ("They used to offer great value, but now every basic feature costs extra.", "NEGATIVE"),
    ("Previously boarding was well organized, though now it is complete chaos.", "NEGATIVE"),
    ("I used to praise their customer support, but now nobody answers the phone.", "NEGATIVE"),
    ("Before the merger the cabins were spotless, whereas now they look dirty.", "NEGATIVE"),
    ("Earlier this route was punctual, yet now delays happen on every trip.", "NEGATIVE"),
    ("I previously trusted this carrier completely, but now I feel let down.", "NEGATIVE"),
    ("Their meals used to be fresh, although now the food is practically inedible.", "NEGATIVE"),
    ("Last year the app worked great, but now it freezes during check-in.", "NEGATIVE"),
    ("The lounge used to be welcoming, whereas now it is noisy and unkempt.", "NEGATIVE"),
    ("At first the agent sounded helpful, yet now they refuse to honor our ticket.", "NEGATIVE"),
    ("They used to handle baggage carefully, but now our suitcase arrived damaged.", "NEGATIVE"),
    ("In the past legroom was generous, though now the seats feel painfully tight.", "NEGATIVE"),
    ("I used to enjoy their loyalty perks, but now the program is worthless.", "NEGATIVE"),
    ("Previously refunds were fast, whereas now we have waited months with no reply.", "NEGATIVE"),
    ("Their communication used to be transparent, yet now passengers are left guessing.", "NEGATIVE"),
    ("Before the schedule cutbacks this flight was convenient, but now it is unusable.", "NEGATIVE"),
    ("The crew used to be attentive, although now they ignore call buttons.", "NEGATIVE"),
    ("Earlier in the week my seat was confirmed, but now they bumped me off.", "NEGATIVE"),
    ("I used to recommend this airline to friends, yet now I tell them to stay away.", "NEGATIVE"),
    ("Their standards used to be industry-leading, whereas now quality has collapsed.", "NEGATIVE"),
]