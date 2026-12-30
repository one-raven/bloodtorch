# Understanding smart home commands

`examples/commands` turns what someone types into something a smart home can act on. You say what the possible answers are, in a text file, and it trains a small model for exactly those:

```sh
tools/fetch_commands.sh
blood build commands.main -o ./commands-model
./commands-model train examples/commands/home     # about 2 seconds
./commands-model read examples/commands/home "Lock up and set the guest bedroom to 68" kitchen bedroom "guest bedroom"
```

```json
[{"topic":"lock","intent":"lock","payload":{},"names":[],"except":[],"unknown":[],"all":false,"text":"lock up","chance":99,"next":"do"},
 {"topic":"thermostat","intent":"set","payload":{"degrees":68},"names":["guest bedroom"],"except":[],"unknown":[],"all":false,"text":"set the guest bedroom to 68","chance":99,"next":"do"}]
```

The model starts from nothing, with no pre-trained model underneath and no code but Blood. It has about a million weights, which take 4 MB, and reads a command in about 90 millionths of a second on an M4 Max.

## What `next` means

| | |
|---|---|
| `do` | It's at least 80% sure |
| `confirm` | Ask first. Labels marked `@confirm` always get this, and so does anything with one of the `careful` words, such as "don't", "if" or "minutes", or with a time such as "at ten" |
| `unclear` | Ask what they meant, because it isn't sure or a value is missing |
| `cannot` | It understood, but the home has no way to do this |
| `ignore` | It isn't a command for the home |

**Keep the `confirm` step.** "Don't unlock the front door" comes out as `unlock`, 99% sure, because the model hardly notices the "don't". Only the rule stops it. The program doesn't control anything itself: that's up to whatever reads its answers.

## Exceptions, and things the home doesn't have

"Turn off all the lights except the bedroom" gives `"all":true` and `"except":["bedroom"]`, and the bedroom is never in `names`. "Turn off all the lights, keep the bedroom on" gives the same, and one slip in a word like "except" is forgiven. If the exception isn't something the home has a name for, as in "everything but the fan", `next` is `unclear`.

It works without commas too, as speech comes: "keep the bedroom on turn off the lights" and "turn off all the lights skip the bedroom" both leave the bedroom alone. "Turn off the lights bedroom on" is `unclear`.

After several requests, an exception goes to each one it could be about. "Turn off the lights and turn off the fan but leave the bedroom on" leaves both alone in the bedroom however they join it, and "turn off the lights and turn on the fan but leave the bedroom on" is only about the lights. "Turn off the lights and lock the front door but leave the bedroom on" gives the exception to the lights too. If it fits neither, as in "turn off the lights and lock the doors but leave the bedroom on", nothing is `do`.

What should stay as it is never goes missing, however they say it. If the answer can't put it in `except`, as with "leave the bedroom fan running", "leave the lights on" after "turn off everything", or a room the home doesn't have, nothing is `do`. "Keep the door locked" and "keep the heat at 68" are requests of their own.

`unknown` lists every word that the phrases for the answer's own label don't use, such as the "red" in "turn off all the red lights", and places or things from your `specific` list that this home has no name for. **Check it before acting.** "Turn on the basement lights" in a home with no basement is `do`, with no names and `"unknown":["basement"]`. Taken without the `unknown`, it would turn on every light. Typos turn up there too.

## Words that limit a request

"Turn off half the lights" must not turn off all of them, so what the answer can't express is never dropped:

| Someone says | The answer |
|---|---|
| "at ten", "at half past ten", "at 7pm", "after dinner" | `confirm`. "Set the lights to 40 at ten" still gives 40, and "at ten percent" is a level |
| "half the lights", "some lights", "one of the lights" | `unclear`, from your `some` list |
| "3 lights", "the 2nd light", "up 5 degrees" | The number is in `unknown`, as is any other that `payload` doesn't use |
| "in here", "this room" | `"unknown":["here"]`, from your `here` list. If you know which room they're in, use it. If not, ask |
| "turn them off", with nothing before it | `unclear` |
| "for a bit", "every night" | `confirm`, from your `careful` list |
| "turn off the lights in the", cut off | `unclear` |
| "will the lights turn off?" | `unclear`, from your `question` list, unless the label is an `ask` one. An answer from an `ask` label needs a word that asks, such as "is", or one that starts that label's own phrases, such as "check". So "turn off the red lights" is never taken for a question |
| "lights off?" | `unclear`, because it could be either. "Can you turn off the lights?" is a request |
| "we could", "it's too", cut off | `unclear`, and never split off from what follows |

## Too little to act on

A request needs something to do and something to do it to. "The lights", "a little", "seventy" and "the fridge" are `unclear`, however sure the model is, because it always picks some label. Words in your `alone` list, such as "pause", are enough by themselves.

- **`@needs arm|alarm`** under a label makes it `unclear` without one of those words. A name counts as what it is, so with "Big Bertha=fan", "Big Bertha" has the word "fan". Use it where a mistake is costly: "stay put" once armed an alarm.
- **`@one`** makes a label `unclear` if two of its `@words` payloads come up, as in "arm the house away or stay".
- **Taken back:** "no", "wait", "make that" and others from your `undo` list make a request `unclear` if they come after its first word. So does "the den lights uh kitchen", where the "uh" may be a correction.
- **A clock time is never a value.** "All the lights at ten" is `unclear`, and not 10 percent. If a time makes the model unsure, as in "lock up at 9", it reads the request again without it.

## Talk that isn't a request

"They set the alarm" has all the words of a request. These are `unclear`, however sure the model is:

| Someone says | Why |
|---|---|
| "I already set the alarm", "they locked the door" | It tells what someone did, as "have you locked up" and "my wife turns off the lights" do. "I want you to set the alarm" still asks for it |
| "My tea is cold", "the closet is on the left" | It says how something is that the phrases don't know, or that the label isn't about |
| "Put my shoes in the closet" | The name only says where |
| "Turn off all the fans", read as the lights | It's about another `kind` of thing |
| "Turn the lights", "turn on" | It doesn't say which way, or what |
| "The attic is dark", "We love the music on" | It could be how they want it. "The attic is too dark" is a request |
| "She's at work", in a home with a "Work" scene | It says where they are. "Start work" still runs it |

- **`@order`** is for labels where a mistake costs most, such as arming an alarm. The label then needs an order, such as "arm the house", with nothing in `unknown`. "Please", "can you", "could you", "I want to" and the like can come first, but "I can arm the house" and "the alarm goes to stay at night" are `unclear`, and so are "an arm away" and "for arm away". "I need the alarm on stay" is fine.
- **`@order brief`** makes the short forms `confirm` instead of `unclear`: "siren stay" or "siren to away", which are only a thing from `@needs` and then a value from `@words`. They could be the end of something else, so they need a yes.
- **`@never that is|thats`** makes a label `unclear` with one of those phrases. The thermostat needs it for "that is hot", and to keep "it's too cool" from making it cooler.

## Typing mistakes

"Turn of the lights" means off, though every word in it is spelled right. "Flip the switch of the lights" and "turn up the lights of", which was cut off, stay as they are. So does "turn the volume of", because only a thing with an `off` label can go off. "Trun", "offf" and "lok" are read as the words in your `typos` list, if only one fits: two letters swapped, or one missing or doubled. A wrong letter isn't put right, because "lick" and "dum" are words too. The answer's `text` has the corrected words. "Turn og the lights" could be on or off, and "un lock" and "onlock" could be the opposite of "lock", so they're `unclear`.

Other typos end up in `unknown`. Don't put a word in `typos` if acting on it by mistake is costly, unless its label has `@confirm`: "unlok" only leads to a question.

## Several requests at once

"Lock up and turn off the lights" gives two answers, and each has its own `next`. One can be `unclear` while the other is `do`: "arm the house and turn off the lights" has to ask about staying or leaving, if the home's alarm needs that, but not about the lights.

- **Shared verbs** go to each thing: "turn off the lights and the fan" gives "turn off the fan" as its second `text`. Names with different kinds are apart too, so in a home whose phrases cover fans and plugs, "switch off the desk lamp, attic fan and kettle" gives three. A value goes to each thing in a list too: "dim the desk lamp, floor lamp and den to 30" is 30 for all of them.
- **A room beside a device** is `unclear` if the room alone would mean something else, as in "turn off the hall and the kettle". The hall has lights, and the kettle is a plug.
- **Different values** stay apart. "The den to 40 and the kitchen to 60" gives two answers, while "dim the kitchen and den lights to 30" gives one with two names.
- **All of something and one more by name**, as in "lock everything and the kitchen", is `unclear`, and so are "lock everything the kitchen" and "lock all the doors front door". As one request they could be read as only the kitchen, or only that door. "All the kitchen lights" and "all the lights hall" are fine. "Turn off everything kitchen" is read as everything in the kitchen.
- **Names that share a word**, as in "lock the front and back door", are both in `names` if the home has a "Front Door" and a "Back Door". If it only has one of them, it's `unclear`. "Lock the front" and "lock the front door and back" work too, if the home says that the doors are a kind of `lock`, as in "Front Door=lock".
- **Every part that names something has to earn its place.** It's an order that starts with one of your `verbs`, a question, an exception, or more of the part before it: only names, kinds of thing and values. Anything else makes the whole answer `unclear`. In "turn off the lights, Grandma likes the den", nobody has to know what the second part means to see that it could matter. This asks too often sometimes: "I want the den lights off and lock up" is `unclear`, though each half works alone.
- **A value stays with its kind of thing.** "Set the hall lights to 30 and the den to 65" is `unclear`, because 65 alone would be a temperature. "65 percent" works. So it is with "and set the den to 65", because "set" doesn't say either, but "dim the den to 65" does. "Set the den to 65 and the hall lights to 30" is `unclear` too.
- **A part that names nothing**, as in "lock the gate and the front door" or "turn off the lights & the kitchen", makes the answer `unclear`, because `names` would only have the rest. "Turn off the lights, in the kitchen" is fine.
- **`&`, `+`, `/`, `;` and full stops between parts** count as a comma, because speech to text writes them. "68.5", "7:30" and "7 p.m." stay whole, and so do signs in a name, such as "AM/FM Radio".
- **"Them" and "it"** take the names from the request before, if that was about the same kind of thing. Otherwise that part is `unclear`.
- **Without an "and"**, as speech often comes, it splits before a word from your `verbs` list if both sides are clear requests. It split 6 of 2,974 real requests this way or at an "and", one of them wrongly.
- **Nothing should go missing.** If it can't split a sentence, and part of it isn't covered by the answer, `next` is `unclear`. So it is when one part says "on" and another "off", as in "all the lights off, the den on".
- **An exception needs something to be an exception to.** "Lock the gate but not the back door" is `unclear` in a home with no gate, because it would lock every other door.
- **They're in order.** "Turn off the lights then turn on the bedroom lights" gives both, so do them one after the other.
- **A scene's name** is a request by itself if you put `scene` in your `alone` list: "good night and lock the front door" gives two. A name alone after another request, as in "turn off the lamp and vacation", gets `confirm`, unless your phrases have it as a request too.
- **`careful` words** count for every part, so each one that would change something needs a yes.

## Your own commands

Make a folder with these files. [`examples/commands/home`](../examples/commands/home) is one to copy.

| File | |
|---|---|
| `intents.txt` | The labels, and ways of saying each |
| `test.csv` | Commands to test on, which it never trains on |
| `real.csv` | Optional. Real commands to learn from |

In `intents.txt`, a label is a topic and an intent, and `ignore` is for everything else:

```
<room> = kitchen|den|hallway
frame polite = {please |can you |}*{ now|}
careful = dont|not|never|minutes
all = all|every
except = except|but|but not
keep = keep|leave
verbs = turn|set|lock
specific = <room>|coffee maker
typos = turn|off|dim|lock
some = half the|some lights
here = here|this room
question = will the|why
undo = no|wait|make that
alone = pause|brighter
kind lights = light|lights|lamp

[lights off] polite
{turn off|kill} the {<room> |}lights

[lights set_brightness] polite
@number brightness 0 100
@words half = {"brightness":50}
{set|dim} the <room> lights to {20|50|75}{| percent}

[lock unlock]
@confirm
unlock the door
```

- **`{a|b}`** picks one, and `<room>` one from the list above. Nothing between two bars means "or leave it out".
- **`*`** in a frame is where the command goes.
- **`seed`** is a whole number that picks the random start for training, and is 1 without it. The same file, data and seed give the same weights. Try a few, and keep the one that gets your own must-work sentences right.
- **`careful`** lists words that always need a yes, and **`all`** ones that mean every device.
- **`except`** lists what starts an exception, **`keep`** words that start one if a whole request comes first, **`verbs`** every word that a request can start with (a part that names a room and starts with another word is `unclear`), **`specific`** what a home may not have, **`some`** words for only part of a group, **`here`** ones for the room they're in, **`question`** ones that make it a question or a remark, such as "the heat is", **`undo`** ones that take it back, **`typos`** ones to read through a slip, **`alone`** ones that are a whole request, and **`kind`** the words for one kind of thing.
- **Teach each label its everyday words.** If `lights brighter` has no phrase with "raise", then "raise the lights" gets `"unknown":["raise"]`, even though the label is right.
- **Teach opposites together.** Phrases for "less cooling" alone made "less heat" warm the house, because the model learned what "less" means from them. Give "more" and "less" of both, and add a `@never` with the ones that would be wrong.
- **`@number`** puts the number in the payload under that name, if it's in the range. Adding `fahrenheit` at the end sends it as hundredths of a degree Celsius. Then 16 to 28 are taken as Celsius, and so is any number from 7 to 35 if they say "celsius". A number with a decimal point, such as 21.5, gets `unclear`.
- **`@words`** gives a payload when one of the phrases comes up.
- **`@any`** is for labels where any words will do, such as scenes, which people ask for by name.
- **`@cannot`** is for things people ask for that the home can't do. Without it, they get mistaken for something it can.
- **`@massive 5 iot_hue_lightoff`** also learns from MASSIVE's requests with that intent, 5 times each. `@massive-rest` gives a label to all the ones no other label takes.

A mistake in the file stops with its line number. Test files have the columns `text,label`, and a third for the payload if you want that checked. `lights on|lights up` means either is right.

## Making it better over time

1. **Collect** commands it got wrong or asked about. They're what people typed at home, so ask before you keep them.
2. **Split them.** Put some in `test.csv`, and the rest in `real.csv` with the label each should have had. A command in `test.csv` is left out of the training, also if it comes from MASSIVE.
3. **Train again.** The new model only replaces the old one if it gets at least as many of `test.csv` right, with no more risky mistakes, which are wrong answers that landed on a `@confirm` label. `--anyway` skips that check.

Each real command counts 20 times. With a small `test.csv`, one command either way can be luck, so the check gets more useful as that file grows. `check DIR` lists every miss.

## Names

Give it the home's own names for rooms, devices and scenes. A new one needs no training. Add what the thing is after an `=`, as in `"Big Bertha=fan"`, and the model reads "fan" where someone wrote the name. Then "lock Big Bertha" is `unclear`, because a fan isn't a lock. That needs a `kind` list for both, as the example home has. The kind can be any word that your phrases use for the thing, and does the most if it's in a `kind` list. "Den=room" is the same as "Den".

**A scene can share its name with a value**, as "Away" does with an alarm's mode. "Arm the house away" is then about the alarm, "run away" and "away mode" run the scene, and "go away" does neither. "Away scene=scene" works the same as "Away=scene".

**It never sees the list of what the home has.** "Turn on the pool heater" can come out as the heating, with `"unknown":["pool"]`, so check that a request makes sense for the home before acting on it.

## Running it on a home server

`./commands-model listen DIR [NAME...]` stays running. It reads a command from each line that comes in, and answers with a line of JSON. A line that isn't valid UTF-8 gets `ignore`. Names are read at the start, so restart it when they change. Starting takes about 8 ms on a Mac, most of it reading `intents.txt`, so running it once for each command works too.

It uses `blas.Ref`, which is matrix maths in plain Blood, so it needs nothing from Apple. On 64-bit ARM Linux, `blood build commands.main --target aarch64-unknown-linux-musl` gives one 1.2 MB file that needs no libraries. That was built and tested in a Debian 13 container on the same Mac, where it gave the same answers on every test below. A home server's chip will be slower. Linux on Intel hasn't been tried.

## How often it's right

For the example home, with its 24 labels:

| Test | Right | Asked what they meant | Acted on, or ignored, wrongly |
|---|---|---|---|
| 2,818 requests by real people, from MASSIVE | 2,731 (96.9%) | 131 | 40 |
| 68 written for this, some of them indirect | 63 | 4 | 3 |

- **MASSIVE is the fair test**: other people wrote it, and only about 1% of its test requests are also among the ones to train on. But it only covers lights, music, and requests that aren't for the home.
- **The other is small, and kinder than real life.** The same author wrote it and the training phrases, and some phrases were added after seeing it. `test.csv` has 138 commands, but the phrases in `intents.txt` can produce 70 of them word for word. Those only show that nothing broke, so the table counts the other 68.
- **Another home's model**, with 42 labels, got 29 of 31. It asked about one of the two it missed. Those 31 are what's left of 50 commands by the same author, without the 19 that its phrases can produce word for word. Some of that was luck: trained four times from different random numbers, it got 27 to 29, and this start was picked for other sentences it had to get right. The rules above don't change that much, and adding more phrases for remarks made it worse, at about 25. Expect real commands to do worse.
- **Check your own test the same way.** A command that your phrases can produce doesn't tell you how the model does on new ones.
- **Luck matters less than it did.** Training starts from random numbers, and with 500 made-up commands for each group of phrases, everyday sentences near the 80% line changed sides from one training to the next. With 1,500 they mostly stay put. Keep a list of sentences that must work, and check it each time.
- **Locks, thermostats and scenes have only been tested on those**, so try them on real commands before relying on them.

## How it works

1. **Words become numbers.** Each word, each pair of neighbours and each run of 4 letters gets 32 numbers, which training adjusts. The runs of letters are there to help with typos.
2. **They're averaged**, go through one hidden layer, and a last layer scores the labels.
3. **Plain code does the rest.** Names are matched and numbers read directly. So are exceptions, and splitting a sentence at "and", "then" and commas.

Training hides 45% of each command, picked at random, so that no single word makes the model sure. Compared with hiding nothing, it got about a quarter fewer wrong without asking on the tests above, and asked about a third more often. That amount was picked on those same tests.

The model sees numbers as one of two words: ones that could be a room's temperature, and the rest. When they were all the same, "set the bedroom to 70" changed the lights.

## What it can't do

- Know which lamp or lock you mean, beyond the names it's given.
- Do things later. "Turn off the lights in ten minutes" comes out as off, with `confirm` because of the "minutes", and the answer doesn't say when.
- Pick out a song or an artist.
- Follow on from the last command, as in "and the kitchen too".
