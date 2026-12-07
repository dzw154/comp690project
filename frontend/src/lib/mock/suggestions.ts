/** What a break suggestion asks the user to do. Kept in step with backend/suggestions.py. */
export const BREAK_SUGGESTIONS = [
  "Go for a 5-minute walk.",
  "Stand up and stretch your neck, shoulders and back.",
  "Get a glass of water.",
  "Look at something 20 feet away for 20 seconds, then close your eyes for a moment.",
  "Take five slow breaths: in for 4 seconds, out for 6.",
  "Step outside or near a window for some fresh air.",
];

export function breakSuggestion(n: number): string {
  return BREAK_SUGGESTIONS[n % BREAK_SUGGESTIONS.length];
}
