// Added to a replay page by the live view. Frames arrive while the match is being played.
const style = document.createElement("style");
style.textContent = `#pick, #speed { display: none; }
  #live { color: #ff8f8f; font-weight: 600; } #live.off { color: #aab2b9; }
  #notes { margin: 22px 0 0; color: #aab2b9; white-space: pre-wrap; overflow-wrap: anywhere; }
  #table { overflow-x: auto; color: #e6e8ea; font: 13px/1.5 ui-monospace, monospace; }`;
document.head.append(style);
document.title = document.title.replace("replays", "live");
document.querySelector("h1").textContent = document.title;
const badge = document.createElement("span"), notes = document.createElement("p"), table = document.createElement("pre");
badge.id = "live"; notes.id = "notes"; table.id = "table";
document.querySelector("header").append(badge);
document.querySelector("main").append(notes, table);

const feed = new EventSource("/events");
const on = (name, act) => feed.addEventListener(name, e => act(JSON.parse(e.data)));
const showBadge = (text, off) => { badge.textContent = text; badge.className = off ? "off" : ""; };
on("start", data => {
  const paused = !playing;
  DATA = data; load(0);
  at = battle.frames.length - 1;
  setPlaying(!paused); draw(); showBadge("● Live");
});
on("frame", frame => {
  battle.frames.push(frame);
  const end = battle.frames.length - 1;
  $("seek").max = end;
  if (playing && end - at > 12) at = end - 1;   // fell behind, or continued after a pause
});
on("end", result => { Object.assign(battle, result, { live: false }); showBadge("Finished, the next match is about to start", true); draw(); });
on("status", status => { notes.textContent = status.lines.join("\n"); table.textContent = status.table; });
feed.onerror = () => showBadge("Not connected: the contest has stopped", true);
