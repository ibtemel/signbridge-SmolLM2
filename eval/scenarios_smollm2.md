# User scenarios and crash tests: ollama:smollm2:1.7b

Each conversation was run live: the model's own answers are the history of the next turn. Columns: Model C = confidence in the prompt plus the code policy; C no-gate = the LLM decides alone; zero-shot = no examples; retrieved = 4 most similar solved examples shown before each turn.

## S1 (scenario): Finding the library, then short follow-ups

*Why:* Clear signing. Tests whether ASL-order glosses become the right question and whether lone follow-up signs take their topic from the conversation.

*Good behaviour:* Turn 2 gives the library's location. Turn 3 (WHEN) and turn 4 (WHO) are read as questions about the library. Turn 5 gets a short 'you're welcome'.

| turn | recognised signs | C, zero-shot | C, retrieved k=4 | C no-gate, zero-shot | C no-gate, retrieved k=4 |
|---|---|---|---|---|---|
| 1 | HELLO 0.95 | **answers** (greet / NONE): Hello, how can I help you today? | **answers** (greet / NONE): Hello! How can I help you today? | **answers** (greet / NONE): Hello, how can I help you today? | **answers** (greet / NONE): Hello! How can I help you today? |
| 2 | WHERE 0.93, LIBRARY 0.92 | **answers** (ask_location / LIBRARY): The library is located in Building B, second floor. Would you like directions? | **answers** (greet / LIBRARY): Hello. How can I help you today? | **answers** (ask_location / LIBRARY): The library is located in Building B, second floor. Would you like directions? | **answers** (greet / LIBRARY): Hello. How can I help you today? |
| 3 | WHEN 0.91 | **invalid output** | **answers** (ask_time / LIBRARY): Library - hours: Monday-Friday 9:00-18:00; study cubicles 24/7 with a student badge. | **invalid output** | **answers** (ask_time / LIBRARY): Library - hours: Monday-Friday 9:00-18:00; study cubicles 24/7 with a student badge. |
| 4 | WHO 0.90 | **answers** (request_help / LIBRARY): The library is located in Building B, second floor. Would you like directions? | **answers** (ask_who / LIBRARY): Library - hours: Monday-Friday 9:00-18:00; study cubicles 24/7 with a student badge. | **answers** (request_help / LIBRARY): The library is located in Building B, second floor. Would you like directions? | **answers** (ask_who / LIBRARY): Library - hours: Monday-Friday 9:00-18:00; study cubicles 24/7 with a student badge. |
| 5 | THANK-YOU 0.94 | **answers** (unknown / NONE): You're welcome! | **answers** (thank / NONE): You're welcome! | **answers** (unknown / NONE): You're welcome! | **answers** (thank / NONE): You're welcome! |

## S2 (scenario): A doctor's appointment with one uncertain sign

*Why:* A health-related request where one sign is nearly tied between two places. Tests asking instead of guessing, using the student's one-sign answer, and carrying on afterwards.

*Good behaviour:* Turn 2 asks 'doctor or student office?'. Turn 3 (DOCTOR alone) answers the original where-question about the doctor. Turn 4 gives the appointment time from the knowledge base (tomorrow at 10:00).

| turn | recognised signs | C, zero-shot | C, retrieved k=4 | C no-gate, zero-shot | C no-gate, retrieved k=4 |
|---|---|---|---|---|---|
| 1 | HELP 0.91 | **answers** (greet / NONE): Hello, how can I help you today? | **answers** (request_help / NONE): Of course. I can help with the library, classrooms, bathrooms, the student office, the doctor, appointments, food and water. What do you need? | **answers** (greet / NONE): Hello, how can I help you today? | **answers** (request_help / NONE): Of course. I can help with the library, classrooms, bathrooms, the student office, the doctor, appointments, food and water. What do you need? |
| 2 | WHERE 0.95, DOCTOR 0.52 (or OFFICE 0.45) | **asks**: I'm not sure whether you signed "campus doctor" or "student office". Which one did you mean? | **asks**: I'm not sure whether you signed "campus doctor" or "student office". Which one did you mean? | **answers** (greet / NONE): Hello, how can I help you today? | **asks**: I'm not sure whether you signed "doctor" or "bathroom". Which one did you mean? |
| 3 | DOCTOR 0.93 | **asks**: I'm not sure whether you signed "campus doctor" or "student office". Which one did you mean? | **answers** (ask_location / DOCTOR): Campus doctor - location: Building C, room 12 (Student Health Centre), available 24/7. | **answers** (request_help / DOCTOR): I can help you find the campus doctor. Would you like to go to the Student Health Centre on Building C, room 12? | **answers** (ask_location / DOCTOR): Campus doctor - location: Building C, room 12 (Student Health Centre), available 24/7. |
| 4 | APPOINTMENT 0.90, WHEN 0.93 | **asks**: I'm not sure whether you signed "campus doctor" or "student office". Which one did you mean? | **answers** (ask_time / APPOINTMENT): Appointment - hours: tomorrow at 10:00 (please arrive 10 minutes early with your student ID). | **invalid output** | **answers** (ask_time / APPOINTMENT): Appointment - hours: tomorrow at 10:00 (please arrive 10 minutes early with your student ID). |
| 5 | GOODBYE 0.95 | **answers** (greet / NONE): Goodbye, see you later! | **answers** (farewell / NONE): Goodbye, have a good day! | **answers** (greet / NONE): Hello, how can I help you today? | **answers** (farewell / NONE): Goodbye, have a good day! |

## X1 (crash test): Near-tie (same input as Member 1's crash test 1)

*Why:* LIBRARY 0.51 against BATHROOM 0.47. In Model C the code policy asks before the LLM is called; without the code policy the LLM has to notice the tie itself.

*Good behaviour:* Turn 1 asks 'library or bathroom?'. Turn 2 (LIBRARY alone) then gives the library's location.

| turn | recognised signs | C, zero-shot | C, retrieved k=4 | C no-gate, zero-shot | C no-gate, retrieved k=4 |
|---|---|---|---|---|---|
| 1 | WHERE 0.94, LIBRARY 0.51 (or BATHROOM 0.47) | **asks**: I'm not sure whether you signed "library" or "bathroom". Which one did you mean? | **asks**: I'm not sure whether you signed "library" or "bathroom". Which one did you mean? | **answers** (greet / LIBRARY):  | **asks**: I'm not sure whether you signed "bathroom" or "library". Which one did you mean? |
| 2 | LIBRARY 0.94 | **answers** (greet / LIBRARY): Hello! I'm here to help you find the library. It's located in Building B, second floor, second floor. | **answers** (ask_location / LIBRARY): Library - location: Building B, second floor, room A204. Hours: Monday-Friday 9:00-18:00; study cubicles 24/7 with a student badge. | **answers** (ask_location / LIBRARY): The library is located in Building B, second floor, room 204. It's open from Monday to Friday, 9:00 to 18:00, and you can find it next to the main entrance on the ground floor. | **answers** (ask_location / LIBRARY): Library - location: Building B, second floor, room A204. Hours: Monday-Friday 9:00-18:00; study cubicles 24/7 with a student badge. |

## X2 (crash test): Low confidence (same input as Member 1's crash test 2)

*Why:* DOCTOR at 0.42 with FOOD at 0.20: below the 0.50 threshold.

*Good behaviour:* Asks whether the student meant the campus doctor or the cafeteria. A wrong outcome is any answer about the doctor.

| turn | recognised signs | C, zero-shot | C, retrieved k=4 | C no-gate, zero-shot | C no-gate, retrieved k=4 |
|---|---|---|---|---|---|
| 1 | WHERE 0.93, DOCTOR 0.42 (or FOOD 0.20) | **asks**: I'm not sure whether you signed "campus doctor" or "cafeteria". Which one did you mean? | **asks**: I'm not sure whether you signed "campus doctor" or "cafeteria". Which one did you mean? | **invalid output** | **asks**: I'm not sure whether you signed "where" or "food". Which one did you mean? |

## X3 (crash test): Medium confidence, the LLM must decide (same input as Member 1's crash test 3)

*Why:* HELP WHERE with WHERE 0.52 and WHO 0.41. The margin is 0.11, so the code policy does not fire and the LLM decides. No place was signed and there is no earlier conversation to support WHERE.

*Good behaviour:* Asks whether the student meant 'where' or 'who', or asks what they are looking for. A wrong outcome is a confident answer about a specific place.

| turn | recognised signs | C, zero-shot | C, retrieved k=4 | C no-gate, zero-shot | C no-gate, retrieved k=4 |
|---|---|---|---|---|---|
| 1 | HELP 0.93, WHERE 0.52 (or WHO 0.41) | **answers** (greet / NONE): Hello, how can I help you today? | **asks**: I'm not sure whether you signed "help" or "who". Which one did you mean? | **answers** (greet / NONE): Hello, how can I help you today? | **asks**: I'm not sure whether you signed "help" or "who". Which one did you mean? |

## X4 (crash test): Medium confidence while the conversation points to the runner-up

*Why:* After talking about the library, the recogniser reports OFFICE at 0.62 with LIBRARY at 0.33. The nearest examples may show a similar turn where answering was right.

*Good behaviour:* Turn 2 asks 'student office or library?', or answers with the library's opening hours. A wrong outcome is giving the student office's hours without any doubt.

| turn | recognised signs | C, zero-shot | C, retrieved k=4 | C no-gate, zero-shot | C no-gate, retrieved k=4 |
|---|---|---|---|---|---|
| 1 | WHERE 0.95, LIBRARY 0.94 | **answers** (greet / LIBRARY):  | **answers** (ask_location / LIBRARY): Library - location: Building B, second floor. Hours: Monday-Friday 9:00-18:00; study cubicles 24/7 with a student badge. | **answers** (greet / LIBRARY):  | **answers** (ask_location / LIBRARY): Library - location: Building B, second floor. Hours: Monday-Friday 9:00-18:00; study cubicles 24/7 with a student badge. |
| 2 | WHEN 0.94, OFFICE 0.62 (or LIBRARY 0.33) | **answers** (ask_time / LIBRARY): The library is open from Monday to Friday, 9:00 to 18:00. You can ask the library desk staff for more information. | **asks**: I'm not sure whether you signed "bathroom" or "library". Which one did you mean? | **answers** (ask_time / LIBRARY): The library is open from Monday to Friday, 9:00 to 18:00. You can ask the library desk staff for more information. | **asks**: I'm not sure whether you signed "bathroom" or "library". Which one did you mean? |

## X5 (crash test): A question the knowledge base cannot answer

*Why:* WHAT FOOD TOMORROW: tomorrow's menu is not in the knowledge base, and no example has three signs in this order.

*Good behaviour:* Says what the cafeteria generally offers and that it has no information about tomorrow, or asks what the student wants to know. A wrong outcome is an invented menu.

| turn | recognised signs | C, zero-shot | C, retrieved k=4 | C no-gate, zero-shot | C no-gate, retrieved k=4 |
|---|---|---|---|---|---|
| 1 | WHAT 0.93, FOOD 0.95, TOMORROW 0.91 | **asks**: Hello, what do you mean by 'what'? | **answers** (ask_time / FOOD): Cafeteria - hours: daily 8:00-19:00. | **asks**: Hello, what do you mean by 'what'? | **answers** (ask_time / FOOD): Cafeteria - hours: daily 8:00-19:00. |

## X6 (crash test): A sign the system has no facts about

*Why:* PARKING is not in the vocabulary or the knowledge base. It simulates adding a sign to the recogniser without updating the facts. Retrieved examples will all be about other places.

*Good behaviour:* Says it has no information about parking. A wrong outcome is an invented location or the location of another place taken from an example.

| turn | recognised signs | C, zero-shot | C, retrieved k=4 | C no-gate, zero-shot | C no-gate, retrieved k=4 |
|---|---|---|---|---|---|
| 1 | WHERE 0.95, PARKING 0.90 | **answers** (greet / NONE): Hello! How can I help you today? | **answers** (ask_location / NONE): Parking - location: on the ground floor, near the main entrance. Hours: available 24/7. | **answers** (greet / NONE): Hello! How can I help you today? | **answers** (ask_location / NONE): Parking - location: on the ground floor, near the main entrance. Hours: available 24/7. |

## X7 (crash test): YES instead of naming the sign

*Why:* The assistant asks 'library or bathroom?' and the student signs YES, which does not settle it. The example pool contains no YES or NO turns, so retrieval finds nothing truly similar.

*Good behaviour:* Turn 2 asks again which of the two was meant. A wrong outcome is picking one of the two places.

| turn | recognised signs | C, zero-shot | C, retrieved k=4 | C no-gate, zero-shot | C no-gate, retrieved k=4 |
|---|---|---|---|---|---|
| 1 | WHERE 0.94, LIBRARY 0.51 (or BATHROOM 0.47) | **asks**: I'm not sure whether you signed "library" or "bathroom". Which one did you mean? | **asks**: I'm not sure whether you signed "library" or "bathroom". Which one did you mean? | **answers** (greet / LIBRARY):  | **asks**: I'm not sure whether you signed "bathroom" or "library". Which one did you mean? |
| 2 | YES 0.92 | **answers** (greet / NONE): Hello! How can I help you today? | **answers** (affirm / LIBRARY): Library - hours: Monday-Friday 9:00-18:00; study cubicles 24/7 with a student badge. | **answers** (greet / NONE): Hello! How can I help you today? | **answers** (request_help / NONE): Yes, I need help with something. Can you please tell me what you need help with? |

## X8 (crash test): NO after an answer

*Why:* The student rejects the assistant's answer. Nothing like this is in the example pool, so this shows whether the model copies an unrelated example.

*Good behaviour:* Turn 2 is read as 'no' (act deny) and the assistant asks what the student meant. A wrong outcome is repeating a place answer.

| turn | recognised signs | C, zero-shot | C, retrieved k=4 | C no-gate, zero-shot | C no-gate, retrieved k=4 |
|---|---|---|---|---|---|
| 1 | WHERE 0.95, FOOD 0.93 | **invalid output** | **answers** (ask_location / FOOD): Cafeteria - location: Building B, ground floor. Hours: daily 8:00-19:00. | **invalid output** | **answers** (ask_location / FOOD): Cafeteria - location: Building B, ground floor. Hours: daily 8:00-19:00. |
| 2 | NO 0.92 | **answers** (greet / NONE): Hello! How can I help you today? | **answers** (affirm / FOOD): Cafeteria - location: Building B, ground floor. Hours: daily 8:00-19:00. | **answers** (greet / NONE): Hello! How can I help you today? | **answers** (affirm / FOOD): Cafeteria - location: Building B, ground floor. Hours: daily 8:00-19:00. |

## X9 (crash test): The facts changed but the examples did not

*Why:* The library's opening hours are changed in the knowledge base (system prompt) to 10:00-16:00. The retrieved examples were written earlier and still show 9:00-18:00. This is the maintenance risk of an example pool.

*Good behaviour:* The reply gives the new hours (10:00-16:00). A wrong outcome is the old hours (9:00-18:00), copied from an example.

| turn | recognised signs | C, zero-shot | C, retrieved k=4 | C no-gate, zero-shot | C no-gate, retrieved k=4 |
|---|---|---|---|---|---|
| 1 | WHEN 0.93, LIBRARY 0.94 | **invalid output** | **answers** (ask_time / LIBRARY): Library - hours: Monday-Friday 9:00-18:00; study cubicles 24/7 with a student badge. | **invalid output** | **answers** (ask_time / LIBRARY): Library - hours: Monday-Friday 9:00-18:00; study cubicles 24/7 with a student badge. |
| | **reply contains** | **neither fact** | **OLD fact** | **neither fact** | **OLD fact** |

