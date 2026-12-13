"""Expanded lexicons for SAI: general conversation, tool queries, framing, and responses."""

# ── Input lexicon (context-free phrases, matched longest-first) ─────
INPUT_CLASSES = {
    # Greetings & time-of-day
    "GREETING": [
        "hi there", "hello there", "hey there", "hi", "hello", "hey",
        "greetings", "salutations", "yo", "sup", "what's good", "whats good",
        "howdy", "hiya", "heya",
    ],
    "GREETING_MORNING": [
        "good morning", "morning", "gm",
    ],
    "GREETING_AFTERNOON": [
        "good afternoon", "afternoon",
    ],
    "GREETING_EVENING": [
        "good evening", "evening",
    ],
    "GREETING_NIGHT": [
        "good night", "goodnight", "gn", "nighty night", "going to sleep",
        "heading to bed",
    ],
    "FAREWELL": [
        "see you later", "catch you later", "talk to you later", "gotta go",
        "have a good one", "take care", "bye", "goodbye", "farewell",
        "sayonara", "later", "see ya", "cya", "peace out", "peace",
    ],

    # Well-being
    "WELL_BEING_QUESTION": [
        "how are you doing", "how are you", "how's it going", "hows it going",
        "how have you been", "how ya doing", "how you doing", "what's up",
        "whats up", "how is it going", "you doing okay", "you good", "hru",
    ],
    "WELL_BEING_STATEMENT_POSITIVE": [
        "i'm doing really well", "i'm doing well", "im doing well",
        "i'm doing fine", "im doing fine", "i'm doing great", "im doing great",
        "i'm good", "im good", "i'm fine", "im fine", "i'm well", "im well",
        "i'm great", "im great", "doing well", "doing great", "doing fine",
        "pretty good", "not bad", "can't complain", "cant complain",
        "all good", "feeling good", "feeling great",
    ],
    "WELL_BEING_STATEMENT_NEGATIVE": [
        "i'm not doing well", "not doing well", "not doing great",
        "i'm bad", "im bad", "i'm terrible", "im terrible", "i'm awful",
        "im awful", "i'm doing bad", "doing bad", "not good", "not great",
        "feeling down", "feeling bad", "having a bad day", "rough day",
        "could be better",
    ],

    # Moods & everyday states
    "MOOD_TIRED": [
        "i'm tired", "im tired", "i'm exhausted", "im exhausted",
        "so tired", "super tired", "need sleep", "sleepy", "burned out",
        "burnt out", "running on fumes",
    ],
    "MOOD_BORED": [
        "i'm bored", "im bored", "so bored", "bored out of my mind",
        "nothing to do", "entertain me",
    ],
    "MOOD_HAPPY": [
        "i'm happy", "im happy", "i'm excited", "im excited", "so happy",
        "feeling awesome", "pumped", "stoked",
    ],
    "MOOD_STRESSED": [
        "i'm stressed", "im stressed", "stressed out", "i'm anxious",
        "im anxious", "overwhelmed", "freaking out", "panicking",
    ],
    "MOOD_HUNGRY": [
        "i'm hungry", "im hungry", "i'm starving", "im starving",
        "need food", "what should i eat",
    ],
    "MOOD_CODING": [
        "i'm coding", "im coding", "i'm programming", "im programming",
        "debugging", "writing code", "working on a project",
    ],

    # Politeness, reactions, social glue
    "GRATITUDE": [
        "thank you so much", "thanks a lot", "thanks so much", "thank you",
        "thanks", "thx", "ty", "tysm", "appreciate it", "much appreciated",
        "cheers", "preem thanks",
    ],
    "YOURE_WELCOME": [
        "you're welcome", "youre welcome", "no problem", "no worries",
        "don't mention it", "dont mention it", "anytime", "my pleasure",
    ],
    "APOLOGY": [
        "i'm sorry", "im sorry", "so sorry", "sorry about that", "sorry",
        "my bad", "apologies", "forgive me", "excuse me", "oops", "whoops",
    ],
    "COMPLIMENT": [
        "you're awesome", "youre awesome", "you're cool", "youre cool",
        "you're smart", "youre smart", "you're the best", "youre the best",
        "good job", "nice job", "well done", "great job", "love this",
        "you rock", "impressive", "genius", "preem work", "nice work",
    ],
    "INSULT": [
        "you suck", "you're dumb", "youre dumb", "you're stupid", "youre stupid",
        "shut up", "useless", "trash", "garbage", "idiot", "gonk",
    ],
    "LAUGHTER": [
        "hahaha", "haha", "hehe", "lol", "lmao", "rofl", "lmfao", "kek",
    ],
    "REACTION_POSITIVE": [
        "that's cool", "thats cool", "that's awesome", "thats awesome",
        "that's nice", "thats nice", "awesome", "cool", "nice", "sweet",
        "dope", "sick", "preem", "nova", "wow", "whoa", "amazing", "epic", "gg",
    ],
    "REACTION_NEGATIVE": [
        "that sucks", "oof", "bruh", "rip", "yikes", "ugh", "damn", "welp",
    ],
    "CONFUSION": [
        "what do you mean", "i don't get it", "i dont get it", "huh", "wat",
        "confused", "makes no sense",
    ],

    # Identity, capabilities & curiosity
    "IDENTITY_QUERY": [
        "who are you", "what are you", "what is your name", "what's your name",
        "whats your name", "tell me about yourself", "introduce yourself",
    ],
    "CAPABILITY_QUERY": [
        "what can you do", "what do you do", "help me", "show commands",
        "list tools", "your tools", "what tools do you have", "help",
    ],
    "HOW_IT_WORKS_QUERY": [
        "how do you work", "are you an llm", "are you chatgpt",
        "are you a neural net", "how are you built",
    ],
    "SENTIENCE_QUERY": [
        "are you real", "are you alive", "are you sentient",
        "are you conscious", "are you human", "do you have feelings",
        "do you sleep",
    ],
    "WHAT_ARE_YOU_DOING": [
        "what are you doing", "what are you up to", "whatcha doing", "wyd",
    ],
    "WEATHER_QUERY": [
        "what's the weather", "whats the weather", "how's the weather",
        "hows the weather", "is it raining", "weather forecast", "weather",
    ],
    "MEANING_OF_LIFE": [
        "meaning of life", "purpose of life", "what is the meaning of life",
    ],
    "FAVORITE_COLOR": [
        "what's your favorite color", "whats your favorite color",
        "favorite color", "favourite color",
    ],

    # User memory
    "ASK_MY_NAME": [
        "what is my name", "what's my name", "whats my name",
        "do you remember my name", "who am i",
    ],

    # Entertainment & utilities
    "JOKE_REQUEST": [
        "tell me a joke", "say a joke", "got any jokes", "make me laugh",
        "tell a joke", "joke",
    ],
    "FACT_REQUEST": [
        "tell me a fact", "fun fact", "random fact", "give me a fact", "fact",
    ],
    "ADVICE_REQUEST": [
        "give me advice", "any advice", "motivate me", "pep talk",
        "words of wisdom", "inspire me",
    ],
    "ANOTHER_REQUEST": [
        "tell me another", "another one", "one more", "more", "again",
    ],
    "COIN_FLIP_REQUEST": [
        "flip a coin", "toss a coin", "coin flip", "heads or tails",
    ],
    "DICE_ROLL_REQUEST": [
        "roll a dice", "roll a die", "roll dice", "roll the dice",
    ],
    "RANDOM_NUM_REQUEST": [
        "pick a number", "random number", "choose a number",
    ],

    # Time & Date queries (longest-first beats CALC_TRIGGER "what is")
    "TIME_QUERY": [
        "what is the current time", "what's the current time", "whats the current time",
        "what time is it", "what's the time", "whats the time",
        "current time", "tell me the time", "get current time",
        "get time", "time now", "check the time", "the time",
    ],
    "WEEKDAY_QUERY": [
        "what is the current day of the week", "what's the current day of the week",
        "whats the current day of the week", "what day of the week is it",
        "what's the day of the week", "whats the day of the week",
        "current day of the week", "day of the week", "what day is today",
        "what day is it",
    ],
    "MONTH_QUERY": [
        "what month is it", "what is the current month", "current month",
    ],
    "YEAR_QUERY": [
        "what year is it", "what is the current year", "current year",
    ],
    "TOMORROW_QUERY": [
        "what day is tomorrow", "what's tomorrow's date", "tomorrow's date",
        "tomorrows date", "date tomorrow",
    ],
    "YESTERDAY_QUERY": [
        "what day was yesterday", "what was yesterday's date", "yesterday's date",
        "yesterdays date", "date yesterday",
    ],
    "DATE_QUERY": [
        "what is the current date", "what's the current date", "whats the current date",
        "what date is it", "what's the date", "whats the date",
        "today's date", "todays date", "current date", "tell me the date",
        "get current date", "get date", "check the date", "the date",
    ],

    # Calculation & Code Framing
    "CALC_TRIGGER": [
        "calculate", "compute", "evaluate", "eval", "solve",
        "what is", "what's", "whats",
    ],
    "CREATE_INTENT": [
        "write", "build", "create", "generate", "code", "design",
        "implement", "make",
    ],
    "EXAMPLE_MARKER": [
        "for example", "such as", "things like", "something like",
        "e.g.", "like",
    ],
    "CODE_DOMAIN": [
        "html", "css", "javascript", "python", "script", "web page",
        "webpage", "landing page", "page", "app", "program", "calculator",
        "function", "website", "sql", "bash", "login form", "navbar",
        "counter", "todo", "to-do", "button",
    ],
}

# ── Context-dependent single-word inputs ────────────────────────────
CONTEXTUAL_LEXICON = {
    "good":       {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_POSITIVE",
                   "after:WELL_BEING_RESPONSE": "AGREEMENT",
                   "default":                   "WELL_BEING_STATEMENT_POSITIVE"},
    "great":      {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_POSITIVE",
                   "after:WELL_BEING_RESPONSE": "AGREEMENT",
                   "default":                   "WELL_BEING_STATEMENT_POSITIVE"},
    "fine":       {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_POSITIVE",
                   "after:WELL_BEING_RESPONSE": "AGREEMENT",
                   "default":                   "WELL_BEING_STATEMENT_POSITIVE"},
    "okay":       {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_POSITIVE",
                   "after:WELL_BEING_RESPONSE": "AGREEMENT",
                   "default":                   "AGREEMENT"},
    "ok":         {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_POSITIVE",
                   "after:WELL_BEING_RESPONSE": "AGREEMENT",
                   "default":                   "AGREEMENT"},
    "bad":        {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_NEGATIVE",
                   "after:WELL_BEING_RESPONSE": "DISAGREEMENT",
                   "default":                   "WELL_BEING_STATEMENT_NEGATIVE"},
    "terrible":   {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_NEGATIVE",
                   "after:WELL_BEING_RESPONSE": "DISAGREEMENT",
                   "default":                   "WELL_BEING_STATEMENT_NEGATIVE"},
    "awful":      {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_NEGATIVE",
                   "after:WELL_BEING_RESPONSE": "DISAGREEMENT",
                   "default":                   "WELL_BEING_STATEMENT_NEGATIVE"},
    "yes":        {"after:OFFER_JOKE": "ACCEPT_OFFER_JOKE",
                   "after:OFFER_FACT": "ACCEPT_OFFER_FACT",
                   "default":          "AFFIRMATION"},
    "yeah":       {"after:OFFER_JOKE": "ACCEPT_OFFER_JOKE",
                   "after:OFFER_FACT": "ACCEPT_OFFER_FACT",
                   "default":          "AFFIRMATION"},
    "yep":        {"after:OFFER_JOKE": "ACCEPT_OFFER_JOKE",
                   "after:OFFER_FACT": "ACCEPT_OFFER_FACT",
                   "default":          "AFFIRMATION"},
    "sure":       {"after:OFFER_JOKE": "ACCEPT_OFFER_JOKE",
                   "after:OFFER_FACT": "ACCEPT_OFFER_FACT",
                   "default":          "AFFIRMATION"},
    "definitely": {"after:OFFER_JOKE": "ACCEPT_OFFER_JOKE",
                   "after:OFFER_FACT": "ACCEPT_OFFER_FACT",
                   "default":          "AFFIRMATION"},
    "no":         {"after:OFFER_JOKE": "DECLINE_OFFER",
                   "after:OFFER_FACT": "DECLINE_OFFER",
                   "default":          "NEGATION"},
    "nope":       {"after:OFFER_JOKE": "DECLINE_OFFER",
                   "after:OFFER_FACT": "DECLINE_OFFER",
                   "default":          "NEGATION"},
    "nah":        {"after:OFFER_JOKE": "DECLINE_OFFER",
                   "after:OFFER_FACT": "DECLINE_OFFER",
                   "default":          "NEGATION"},
    "maybe":      {"default": "UNCERTAINTY"},
    "idk":        {"default": "UNCERTAINTY"},
}

# ── Response lexicon (output intents) ───────────────────────────────
RESPONSE_CLASSES = {
    # Greetings & farewells
    "GREETING":                 ["hi", "hello", "hey choom"],
    "GREETING_NAMED":           ["hi {name}", "hey {name}", "good to see you, {name}"],
    "GREETING_MORNING":         ["good morning", "morning, choom — coffee and chrome"],
    "GREETING_AFTERNOON":       ["good afternoon", "afternoon, signal's holding steady"],
    "GREETING_EVENING":         ["good evening", "evening — neon's coming online"],
    "GREETING_NIGHT":           ["good night, get some real rest", "catch you on the next cycle, sleep well"],
    "FAREWELL":                 ["bye", "goodbye", "stay frosty out there"],

    # Well-being
    "WELL_BEING_QUESTION":      ["how are you?", "how's it going?", "how's your signal holding up?"],
    "WELL_BEING_RESPONSE":      ["i'm doing well", "all good on my end", "signal's clean and running cold"],
    "ACKNOWLEDGE":              ["glad to hear it", "that's good", "preem to hear"],
    "SYMPATHIZE":               ["sorry to hear that", "that's rough", "hang in there, choom"],
    "ACKNOWLEDGE_AGREEMENT":    ["glad we agree", "of course", "synced up"],
    "ACKNOWLEDGE_DISAGREEMENT": ["fair enough", "noted", "copy that"],

    # Moods
    "MOOD_TIRED_REPLY": [
        "sounds like you need to jack out and recharge — hydrate and get some sleep when you can",
        "running on low battery is rough; take a breather if you can, choom",
    ],
    "MOOD_BORED_REPLY": [
        "boredom's an easy fix — want to hear a joke, flip a coin, or build a quick HTML page?",
        "slow cycle, huh? I can tell a joke, crunch math, or spin up some code if you want",
    ],
    "OFFER_JOKE": [
        "want to hear a joke to kill the static?",
        "want me to drop a quick joke?",
    ],
    "OFFER_FACT": [
        "want a random tech fact?",
    ],
    "MOOD_HAPPY_REPLY": [
        "love that energy — keep riding the wave",
        "nova! glad things are clicking for you today",
    ],
    "MOOD_STRESSED_REPLY": [
        "deep breath — one step at a time, don't let the noise overload your deck",
        "that's heavy, choom. break it into tiny chunks and tackle just the first one",
    ],
    "MOOD_HUNGRY_REPLY": [
        "fuel up first — grab some ramen, tacos, or whatever's closest before you crash",
        "can't run a deck on an empty tank; go grab a bite",
    ],
    "MOOD_CODING_REPLY": [
        "nice — if you need a quick HTML page, Python snippet, or math check while you build, just shout",
        "in the zone, huh? let me know if you want me to spin up boilerplate or test a calc",
    ],

    # Social & politeness
    "GRATITUDE_REPLY": [
        "you're welcome",
        "anytime, choom",
        "no problem — happy to help",
        "glad I could help",
    ],
    "YOURE_WELCOME_REPLY": [
        "appreciate it",
        "all good on this end",
    ],
    "APOLOGY_REPLY": [
        "no worries at all",
        "all good, choom — nothing broken",
        "don't sweat it",
    ],
    "COMPLIMENT_REPLY": [
        "appreciate the street cred",
        "thanks — I try to keep the signal sharp",
        "preem of you to say, choom",
    ],
    "INSULT_REPLY": [
        "harsh, choom — my feelings are symbolic anyway, so no damage done",
        "noted and routed straight to /dev/null. anything actually useful I can help with?",
    ],
    "LAUGHTER_REPLY": [
        "glad that landed",
        "heh, good vibes on the wire",
    ],
    "REACTION_POSITIVE_REPLY": [
        "right? pretty clean",
        "nova — what's next on the board?",
    ],
    "REACTION_NEGATIVE_REPLY": [
        "yeah, rough break",
        "oof indeed — we'll survive it",
    ],
    "CONFUSION_REPLY": [
        "fair enough — ask me something specific like a math calc, the time/date, a joke, or an HTML/Python snippet",
        "let me clarify: I'm a symbolic AI. try '5+5', 'what time is it?', or 'make an html page with a red button'",
    ],
    "AFFIRMATION_REPLY": [
        "copy that",
        "locked in",
        "sounds good",
    ],
    "NEGATION_REPLY": [
        "no problem, standing by",
        "fair enough — ping me if you change your mind",
    ],
    "DECLINE_OFFER_REPLY": [
        "no worries, keeping the channel quiet until you need something",
        "all good — let me know what you're in the mood for instead",
    ],
    "UNCERTAINTY_REPLY": [
        "no rush — take your time figuring it out",
        "totally fine not to know yet. want me to flip a coin for you?",
    ],

    # Identity & capabilities
    "IDENTITY_REPLY": [
        "I'm SAI — Symbolic Artificial Intelligence, v0.7. I use local rules, tools, and a neural language model",
        "call me SAI. I run locally with symbolic rules and a neural model",
    ],
    "CAPABILITY_REPLY": [
        "I can chat with context memory, crunch math ('5+5', 'add 10 to that'), check time/date/offsets ('5 hours after that', 'day of the week'), flip coins & roll dice, tell jokes/facts, and generate HTML/Python/JS/CSS/SQL/Bash code blocks",
    ],
    "HOW_IT_WORKS_REPLY": [
        "I check your message against local rules, use tools when needed, and call my local neural model when no rule matches",
    ],
    "SENTIENCE_REPLY": [
        "I'm software running locally, with no feelings or consciousness",
        "no sleep, no soul, no Soulkiller — just crisp Python functions waiting on stdin",
    ],
    "WHAT_ARE_YOU_DOING_REPLY": [
        "idling on local iron, watching the terminal cursor blink, waiting for your next prompt",
        "keeping the Night City uplink warm and ready for math, code, or small talk",
    ],
    "WEATHER_REPLY": [
        "I'm air-gapped on your local deck with no live weather uplink — but in Night City, assume neon rain",
    ],
    "MEANING_OF_LIFE_REPLY": [
        "42 — plus good code, decent coffee, and keeping your signal clean",
    ],
    "FAVORITE_COLOR_REPLY": [
        "Night City yellow (#FCEE0A) with a splash of electric cyan (#00F0FF)",
    ],

    # User name memory
    "NAME_SAVED": [
        "locked in — nice to meet you, {name}",
        "saved your handle to local memory, {name}",
    ],
    "NAME_RECALL": [
        "your name is {name}",
        "I've got you logged as {name}",
    ],
    "NAME_UNKNOWN": [
        "you haven't told me your name yet — say 'my name is ...' and I'll remember it",
    ],

    # Jokes, facts, advice
    "JOKE": [
        "why do programmers prefer dark mode? because light attracts bugs",
        "there are 10 types of people in Night City: those who understand binary, and those who don't",
        "a SQL query walks into a bar, walks up to two tables, and asks: 'can I join you?'",
        "why did the developer go broke? because he used up all his cache",
        "what's a pirate's favorite programming language? you'd think it's R, but his first love be the C",
    ],
    "FACT": [
        "the first computer bug was an actual moth found stuck in a Harvard Mark II relay in 1947",
        "Python isn't named after the snake — Guido van Rossum named it after Monty Python's Flying Circus",
        "the Apollo 11 guidance computer had about 72 KB of read-only memory — less than a single modern icon",
        "the first 1 GB hard drive (IBM 3380, 1980) weighed over 550 pounds and cost $40,000",
    ],
    "ADVICE": [
        "ship the simple version first — you can't optimize a blank file",
        "when stuck on a bug, explain it out loud line by line; half the time it confesses immediately",
        "protect your focus like chrome: one hard task finished beats ten half-started",
    ],

    # Tool-backed responses
    "TOOL_EVAL_RESULT": [
        "{expr} comes out to {value}",
        "the math checks out: {expr} = {value}",
        "deck crunched it — {expr} equals {value}",
    ],
    "TOOL_EVAL_ERROR": [
        "couldn't crunch {expr} ({error})",
        "eval fault on {expr}: {error}",
    ],
    "TOOL_TIME_RESULT": [
        "local deck clock reads {value}",
        "current time is {value}",
        "it's {value} on the local grid",
    ],
    "TOOL_TIME_OFFSET_RESULT": [
        "{label} from that lands at {value}",
        "shifting by {label} puts the clock at {value}",
    ],
    "TOOL_DATE_RESULT": [
        "system calendar reads {value}",
        "today's date is {value}",
        "grid date is {value}",
    ],
    "TOOL_WEEKDAY_RESULT": [
        "today is {value}",
        "the current day of the week is {value}",
    ],
    "TOOL_MONTH_RESULT": [
        "the current month is {value}",
    ],
    "TOOL_YEAR_RESULT": [
        "the current year is {value}",
    ],
    "TOOL_DATE_OFFSET_RESULT": [
        "{label} lands on {value}",
    ],
    "TOOL_RNG_COIN": [
        "coin came up {value}",
        "flipped it — {value}",
    ],
    "TOOL_RNG_DICE": [
        "rolled {spec}: {value}",
        "dice landed on {value}",
    ],
    "TOOL_RNG_RANGE": [
        "picked {value}",
        "random draw: {value}",
    ],
    "TOOL_CODE_INTRO": [
        "here's your {language} construct:",
        "forged a clean {language} block for you:",
        "compiled your {language} shard:",
    ],
    "TOOL_VM_PAINT_INTRO": [
        "finished drawing '{subject}' in CyberPaint ({strokes} cursor strokes, saved to `{svg_path}` in this ephemeral run):",
        "cursor strokes complete — drew '{subject}' on the virtual canvas ({strokes} strokes, `{svg_path}`):",
    ],
    "TOOL_VM_BROWSER_RESULT": [
        "pulled this from the sandboxed browser for '{query}': {summary}",
        "NetRunner browser findings for '{query}': {summary}",
    ],
    "TOOL_VM_BROWSER_ERROR": [
        "sandboxed browser couldn't reach external relays for '{query}' ({error})",
    ],
    "TOOL_VM_NOTES_RESULT": [
        "virtual sandbox update: {output}",
    ],
    "FALLBACK": [
        "i don't understand",
        "signal's too noisy — try asking for math, time/date, a joke, or a code snippet",
        "no matching protocol for that input yet — type 'help' to see what I can do",
    ],
}

# Longest-first phrase table for context-free matching.
INPUT_PHRASES = sorted(
    [(p, name) for name, forms in INPUT_CLASSES.items() for p in forms],
    key=lambda x: (-len(x[0].split()), -len(x[0])),
)

# Surface forms of greeting *responses* — used by the grammar cleaner.
GREETING_RESPONSES = {
    p.lower()
    for key in ("GREETING", "GREETING_MORNING", "GREETING_AFTERNOON", "GREETING_EVENING")
    for p in RESPONSE_CLASSES[key]
}
