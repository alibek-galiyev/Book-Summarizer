Write a flashcard entry for each of these {count} words from the book "{title}". Each word is given in its dictionary form, followed by a sentence from the book where it appears.

{words}

Answer with a JSON array that has exactly one object per word, in the same order, each with these keys:

[
  {{"word": "the word exactly as given", "definition": "short English definition", "translation": "translation into {language}", "formed_from": "Base form, or what the word is built from", "sentence": "a very simple new sentence using the word"}}
]
