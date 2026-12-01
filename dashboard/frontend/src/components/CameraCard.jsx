import { useEffect, useRef, useState } from "react";
import GradeChip from "./GradeChip.jsx";

async function responseJson(response) {
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail || response.statusText || "Pengujian webcam gagal");
  return body;
}

export default function CameraCard({ live }) {
  const [failed, setFailed] = useState(false);
  const [nonce, setNonce] = useState(0);
  const [mode, setMode] = useState("monitor");
  const [stream, setStream] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const videoRef = useRef(null);
  const cameraOk = live.state?.camera_ok && !live.state?.stale;

  useEffect(() => {
    if (videoRef.current) videoRef.current.srcObject = stream;
    return () => stream?.getTracks().forEach((track) => track.stop());
  }, [stream]);

  async function startTestCamera() {
    setError("");
    setResult(null);
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Webcam memerlukan localhost atau koneksi HTTPS yang aman");
      }
      setStream(await navigator.mediaDevices.getUserMedia({ video: true, audio: false }));
    } catch (err) {
      setError(err.message || "Izin atau perangkat webcam tidak tersedia");
    }
  }

  async function classifyFrame() {
    if (!videoRef.current?.videoWidth) return;
    setBusy(true);
    setError("");
    try {
      const canvas = document.createElement("canvas");
      canvas.width = videoRef.current.videoWidth;
      canvas.height = videoRef.current.videoHeight;
      const context = canvas.getContext("2d");
      if (!context) throw new Error("Browser tidak dapat menyiapkan gambar webcam");
      context.drawImage(videoRef.current, 0, 0);
      const image = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
      if (!image) throw new Error("Browser gagal mengambil frame webcam");
      const form = new FormData();
      form.append("file", image, "webcam.jpg");
      setResult(await fetch("/api/test/webcam", { method: "POST", body: form }).then(responseJson));
    } catch (err) {
      setError(err.message || "Pengujian webcam gagal");
    } finally {
      setBusy(false);
    }
  }

  function showMonitor() {
    setStream(null);
    setResult(null);
    setError("");
    setMode("monitor");
  }

  return (
    <section className="card camera">
      <div className="card-head">
        <h2>Kamera</h2>
        <div className="seg" role="group" aria-label="Mode kamera">
          <button className={mode === "monitor" ? "active" : ""} onClick={showMonitor}>Pantau alat</button>
          <button className={mode === "test" ? "active" : ""} onClick={() => setMode("test")}>Uji tanpa serial</button>
        </div>
      </div>
      <div className="camera-frame">
        {mode === "test" ? (
          stream ? <video ref={videoRef} autoPlay playsInline muted aria-label="Pratinjau webcam untuk pengujian" /> :
            <div className="camera-empty"><p>Uji pipeline dengan webcam browser tanpa controller, serial, atau hardware sortir.</p></div>
        ) : cameraOk && !failed ? (
          <img key={nonce} src={`/stream?n=${nonce}`} alt="Tampilan langsung kamera stasiun foto" onError={() => setFailed(true)} />
        ) : (
          <div className="camera-empty">
            <p>{cameraOk === false || live.state?.stale ? "Belum ada gambar dari controller" : "Menunggu kamera"}</p>
            <button onClick={() => { setFailed(false); setNonce((n) => n + 1); }}>Muat ulang stream</button>
          </div>
        )}
      </div>
      {mode === "test" ? (
        <div className="camera-test-controls">
          <div className="row">
            {!stream ? <button onClick={startTestCamera}>Aktifkan webcam</button> :
              <button onClick={() => setStream(null)}>Matikan webcam</button>}
            <button disabled={!stream || busy} onClick={classifyFrame}>{busy ? "Menilai..." : "Ambil & nilai tomat"}</button>
          </div>
          {error && <p className="error small" role="alert">{error}</p>}
          {result && (
            <div className="camera-test-result" aria-live="polite">
              <GradeChip grade={result.tomato.grade} />
              <div>
                <strong>Grade {result.tomato.grade} · {result.prediction.ripeness.class}</strong>
                <p className="muted small">
                  Cacat: {result.prediction.defect.level == null ? "cacat tidak dinilai" :
                    `${result.prediction.defect.class} (${Math.round(result.prediction.defect.confidence * 100)}%)`}
                  {" · "}grade berdasarkan {result.prediction.grade_basis === "ripeness+defect" ? "kematangan dan cacat" : "kematangan"}
                  {result.prediction.defect.reason === "crop_gagal" ? " (crop cacat gagal)" : ""}
                </p>
              </div>
            </div>
          )}
        </div>
      ) : <p className="muted small">Mode pantau menampilkan frame controller; webcam langsung dapat diuji tanpa serial pada tab sebelah.</p>}
    </section>
  );
}
