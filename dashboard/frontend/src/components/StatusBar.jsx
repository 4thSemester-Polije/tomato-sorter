import { STATE_LABEL } from "../format.js";

export default function StatusBar({ live }) {
  const { connected, state } = live;
  const connectionLabel = (value) => state?.stale || value == null ? "-" : value ? "OK" : "OFF";
  const connectionClass = (value) =>
    state?.stale || value == null ? "pill" : value ? "pill on" : "pill off";
  let tone = "ok";
  let title = "Menunggu data";
  let sub = "";
  if (!connected) {
    tone = "off";
    title = "Dashboard terputus";
    sub = "Mencoba menyambung ulang...";
  } else if (!state || state.stale) {
    tone = "off";
    title = "Controller tidak aktif";
    sub = "Jalankan: python -m controller.main";
  } else {
    title = STATE_LABEL[state.state] ?? state.state;
    if (state.state === "ERR") tone = "err";
    else if (state.state === "READY") tone = "ok";
    else tone = "busy";
    sub = [
      state.firmware_id != null && `Tomat #${state.firmware_id}`,
      state.message,
    ]
      .filter(Boolean)
      .join(" · ");
    if (state.state === "DONE")
      sub += (sub ? " · " : "") + "selesai menurut waktu tempuh";
  }
  return (
    <header
      className={`status status-${tone}`}
      role="status"
      aria-live="polite"
    >
      <div className="brand">
        <span className="logo" aria-hidden="true">
          🍅
        </span>
        <div>
          <h1>Tomato Sorter</h1>
          <p className="muted">SMART SORTING · LIVE MONITOR</p>
        </div>
      </div>
      <div className="status-main">
        <span className="dot" />
        <div>
          <strong>{title}</strong>
          {sub && <span className="status-sub">{sub}</span>}
        </div>
      </div>
      <ul className="pills">
        <li className={connectionClass(state?.serial_ok)}>
          Serial {connectionLabel(state?.serial_ok)}
        </li>
        <li className={connectionClass(state?.wifi_ok)}>
          Wi-Fi {connectionLabel(state?.wifi_ok)}
        </li>
        <li className={connectionClass(state?.mqtt_ok)}>
          MQTT {connectionLabel(state?.mqtt_ok)}
        </li>
        <li className={connectionClass(state?.camera_ok)}>
          Kamera {connectionLabel(state?.camera_ok)}
        </li>
      </ul>
    </header>
  );
}
