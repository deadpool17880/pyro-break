import React, { useEffect, useRef } from 'react';
import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw, Wind } from 'lucide-react';
import { DT_MIN, MAX_MINUTES } from '../engine/firePhysics';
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

      <div className="timeline-step-group">
        <button
          type="button"
          className="timeline-btn icon-only"
          onClick={() => onChangeMinute(Math.max(0, currentMinute - DT_MIN))}
          disabled={currentMinute <= 0}
          title="Step back 10 minutes"
          aria-label="Step back 10 minutes"
        >
          <ChevronLeft size={14} />
        </button>
        <button
          type="button"
          className="timeline-btn icon-only"
          onClick={() => onChangeMinute(Math.min(MAX_MINUTES, currentMinute + DT_MIN))}
          disabled={currentMinute >= MAX_MINUTES}
          title="Step forward 10 minutes"
          aria-label="Step forward 10 minutes"
        >
          <ChevronRight size={14} />
        </button>
        <MagneticButton
          type="button"
          className="timeline-btn icon-only"
          onClick={onReset}
          title="Restart 10-min simulation playback from T+0m"
          aria-label="Restart simulation"
        >
          <RotateCcw size={13} />
        </MagneticButton>
      </div>

      <div className="timeline-slider-wrap">
        <div className="timeline-track-host">
          {shiftPct >= 0 && (
            <button
              type="button"
              className={`wind-shift-marker ${isShifted ? 'active' : ''}`}
              style={{ left: `${shiftPct}%` }}
              onClick={() => onChangeMinute(shiftMin)}
              title={`Jump to mid-run wind shift at T+${shiftMin}m (+${windVeerDeg}° veer & drying)`}
            >
              <Wind size={9} />
              <span>Shift {shiftMin}m</span>
            </button>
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
