const ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";

/** ULID-like prefixed ID (`ses_`, `prd_`, `jst_`, `dec_`, `act_`, `rsp_`, `cmd_`). */
export function newId(prefix: string): string {
  let time = Date.now();
  let t = "";
  for (let i = 0; i < 10; i++) {
    t = ALPHABET[time % 32] + t;
    time = Math.floor(time / 32);
  }
  let r = "";
  for (let i = 0; i < 16; i++) r += ALPHABET[Math.floor(Math.random() * 32)];
  return `${prefix}_${t}${r}`;
}
