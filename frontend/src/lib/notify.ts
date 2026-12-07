/**
 * Optional system (browser) notifications for break suggestions, in addition to the
 * in-app toast. Permission is asked once, from the "Start replay" click.
 */
export function requestNotificationPermission(): void {
  try {
    if (typeof Notification !== "undefined" && Notification.permission === "default") void Notification.requestPermission();
  } catch {
    /* unsupported browser: the in-app toast still shows */
  }
}

export function notifySystem(title: string, body: string): void {
  try {
    if (typeof Notification === "undefined" || Notification.permission !== "granted") return;
    new Notification(title, { body, tag: "neuroassist-break" });
  } catch {
    /* some browsers only allow notifications from a service worker */
  }
}
