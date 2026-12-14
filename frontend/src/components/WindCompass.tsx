import React, { useRef, useState } from 'react';

interface WindCompassProps {
  windFromDeg: number;
  windSpeedKmh: number;
  onChangeDeg: (deg: number) => void;
}

const COMPASS_LABELS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];

export function formatBearing(deg: number): string {
  const norm = ((deg % 360) + 360) % 360;
  const idx = Math.round(norm / 45) % 8;
  return `${Math.round(norm)}° ${COMPASS_LABELS[idx]}`;
}

export const WindCompass: React.FC<WindCompassProps> = ({
  windFromDeg,
  windSpeedKmh,
  onChangeDeg,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const pushDeg = (windFromDeg + 180) % 360;

  const updateFromPointer = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const dx = clientX - cx;
    const dy = clientY - cy;
    // Pointer sets the direction wind BLOWS TOWARD (intuitive for judges!), then convert to windFromDeg
    let pushAngle = (Math.atan2(dx, -dy) * 180) / Math.PI;
    if (pushAngle < 0) pushAngle += 360;
    const newFrom = Math.round((pushAngle + 180) % 360);
    onChangeDeg(newFrom);
  };

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    updateFromPointer(e.clientX, e.clientY);
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!dragging) return;
    updateFromPointer(e.clientX, e.clientY);
  };

  const handlePointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (dragging) {
      e.currentTarget.releasePointerCapture(e.pointerId);
      setDragging(false);
    }
  };

  const rad = (pushDeg * Math.PI) / 180;
  const tipX = 50 + Math.sin(rad) * 33;
  const tipY = 50 - Math.cos(rad) * 33;
  const tailX = 50 - Math.sin(rad) * 26;
  const tailY = 50 + Math.cos(rad) * 26;

  return (
    <div className="wind-compass-wrap">
      <svg
        ref={svgRef}
        viewBox="0 0 100 100"
        className="wind-compass-svg"
        role="slider"
        aria-label="Wind direction compass (drag to set spread direction)"
        aria-valuemin={0}
        aria-valuemax={359}
        aria-valuenow={Math.round(windFromDeg)}
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
            e.preventDefault();
            onChangeDeg((windFromDeg + 15) % 360);
          } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
            e.preventDefault();
            onChangeDeg((windFromDeg + 345) % 360);
          }
        }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      >
        <circle cx="50" cy="50" r="44" className="compass-ring" />
        <circle cx="50" cy="50" r="32" className="compass-inner-ring" />
        <text x="50" y="13" textAnchor="middle" className="compass-cardinal">N</text>
        <text x="89" y="53" textAnchor="middle" className="compass-cardinal">E</text>
        <text x="50" y="94" textAnchor="middle" className="compass-cardinal">S</text>
        <text x="11" y="53" textAnchor="middle" className="compass-cardinal">W</text>

        <line x1={tailX} y1={tailY} x2={tipX} y2={tipY} className="compass-arrow-shaft" />
        <circle cx={tailX} cy={tailY} r="3.5" className="compass-tail" />
        <polygon
          points="0,-7 5,4 -5,4"
          transform={`translate(${tipX}, ${tipY}) rotate(${pushDeg})`}
          className="compass-arrow-head"
        />
        <circle cx="50" cy="50" r="4" className="compass-hub" />
      </svg>
      <div className="wind-compass-readout">
        <div className="wind-row">
          <span className="muted">Pushing</span>
          <strong className="accent-cyan">→ {formatBearing(pushDeg)}</strong>
        </div>
        <div className="wind-row">
          <span className="muted">Meteo From</span>
          <span>{formatBearing(windFromDeg)}</span>
        </div>
        <div className="wind-row">
          <span className="muted">Intensity</span>
          <span className={windSpeedKmh >= 35 ? 'danger-text' : windSpeedKmh >= 22 ? 'warn-text' : 'ok-text'}>
            {windSpeedKmh >= 35 ? 'Extreme Crown Risk' : windSpeedKmh >= 22 ? 'High Spread' : 'Moderate'}
          </span>
        </div>
      </div>
    </div>
  );
};
