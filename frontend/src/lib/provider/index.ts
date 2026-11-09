import type { DataMode } from "@/lib/contract/types";
import { httpProvider } from "./http";
import { mockProvider } from "./mock";
import type { DataProvider } from "./types";

export function providerForMode(mode: DataMode): DataProvider {
  return mode === "mock" ? mockProvider : httpProvider;
}

/** Mock sessions live in memory; anything else is looked up on the backend. */
export function providerForSession(sessionId: string): DataProvider {
  return mockProvider.hasSession(sessionId) ? mockProvider : httpProvider;
}

export type { DataProvider } from "./types";
