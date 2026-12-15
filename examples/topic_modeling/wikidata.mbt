// Wikidata English descriptions (CC0). Comments identify item and revision.
// Lowercase, strip commas and semicolons, remove common function words.

///|
let descriptions : Array[String] = [
  // Mercury Q308@2582169390
  "first planet sun smallest among all tellurian extreme temperatures",
  // Earth Q2@2582671335
   "third planet sun solar system",
  // Mars Q111@2582092552
   "fourth planet sun tellurian orange-red due iron oxide",
  // Jupiter Q319@2582169496
   "fifth planet solar system largest among all gaseous giant mainly composed hydrogen helium",
  // Python Q28865@2582169222
   "general-purpose programming language",
  // Java Q251@2582093256
   "object-oriented programming language",
  // JavaScript Q2005@2582168171
   "high-level programming language",
  // C++ Q2407@2582168594
   "general-purpose programming language",
  // Berlin Q64@2582678471
   "federated state capital largest city germany",
  // Paris Q90@2582674429
   "capital most populous city france",
  // London Q84@2582453852
   "capital largest city england united kingdom",
  // Rome Q220@2582450278
   "capital largest city italy",
]

///|
let categories : Array[String] = [
  "planet", "planet", "planet", "planet", "language", "language", "language", "language",
  "capital", "capital", "capital", "capital",
]

///|
let held_out : Array[String] = [
  // Saturn Q193@2582092905
  "sixth planet solar system ring system mainly composed ice particles",
]
