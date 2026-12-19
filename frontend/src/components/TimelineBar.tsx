import React, { useEffect, useRef } from 'react';
import { Play, Pause, RotateCcw, Wind } from 'lucide-react';
import { MAX_MINUTES } from '../engine/firePhysics';
import { MagneticButton } from './MotionUI';

interface TimelineBarProps {
  currentMinute: number;
  windShiftStep: number;
  windVeerDeg: number;
  isPlaying: boolean;
  onChangeMinute: (min: number) => void;
  onTogglePlay: () => void;
  onReset: () => void;
}

export const TimelineBar: React.FC<TimelineBarProps> = ({
  currentMinute,
  windShiftStep,
  windVeerDeg,
  isPlaying,
  onChangeMinute,
  onTogglePlay,
  onReset,
}) => {
  const sliderRef = useRef<HTMLInputElement | null>(null);
  const shiftMin = windShiftStep > 0 ? Math.min(MAX_MINUTES, windShiftStep * 10) : -1;
  const shiftPct = shiftMin > 0 ? (shiftMin / MAX_MINUTES) * 100 : -1;
  const isShifted = shiftMin > 0 && currentMinute >= shiftMin;

  useEffect(() => {
    const el = sliderRef.current;
    if (!el) return;
    el.style.setProperty('--attr-min', '0');
    el.style.setProperty('--attr-max', String(MAX_MINUTES));
    el.style.setProperty('--control-value', String(currentMinute));
  }, [currentMinute]);

  return (
    <div className="timeline-bar" role="region" aria-label="Fire simulation timeline">
      <MagneticButton
        type="button"
        className="timeline-btn"
        onClick={onTogglePlay}
        aria-label={isPlaying ? 'Pause simulation playback' : 'Play simulation playback'}
      >
        {isPlaying ? <Pause size={15} /> : <Play size={15} />}
        <span>{isPlaying ? 'Pause' : 'Play'}</span>
      </MagneticButton>

      <MagneticButton
        type="button"
        className="timeline-btn icon-only"
        onClick={onReset}
        title="Restart 10-min simulation playback from T+0m"
        aria-label="Restart simulation"
      >
        <RotateCcw size={14} />
      </MagneticButton>

      <div className="timeline-slider-wrap">
        <div className="timeline-track-host">
          {shiftPct >= 0 && (
            <div
              className={`wind-shift-marker ${isShifted ? 'active' : ''}`}
              style={{ left: `${shiftPct}%` }}
              title={`Mid-run wind shift at T+${shiftMin}m (+${windVeerDeg}° veer & drying)`}
            >
              <Wind size={9} />
              <span>Shift {shiftMin}m</span>
            </div>
          )}
          <input
            ref={sliderRef}
            id="timeline-scrubber"
            type="range"
            min={0}
            max={MAX_MINUTES}
            step={10}
            value={currentMinute}
            aria-label="Simulation time in 10-minute intervals"
            aria-valuetext={`T plus ${currentMinute} minutes (step ${Math.round(currentMinute / 10)})`}
            onChange={(e) => onChangeMinute(Number(e.target.value))}
          />
        </div>
        <div className="timeline-ticks">
          <span>T+0m</span>
          <span>T+90m</span>
          <span>T+180m</span>
          <span>T+270m</span>
          <span>T+360m</span>
        </div>
      </div>

      <div className="timeline-clock">
        <span className="clock-label">
          STEP {Math.round(currentMinute / 10)}/36 {isShifted ? '· VEERED' : ''}
        </span>
        <strong>T+{currentMinute}m</strong>
      </div>
    </div>
  );
};
