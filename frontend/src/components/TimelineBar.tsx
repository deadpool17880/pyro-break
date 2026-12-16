import React, { useEffect, useRef } from 'react';
import { Play, Pause, RotateCcw } from 'lucide-react';
import { MagneticButton } from './MotionUI';

interface TimelineBarProps {
  currentMinute: number;
  isPlaying: boolean;
  onChangeMinute: (min: number) => void;
  onTogglePlay: () => void;
  onReset: () => void;
}

export const TimelineBar: React.FC<TimelineBarProps> = ({
  currentMinute,
  isPlaying,
  onChangeMinute,
  onTogglePlay,
  onReset,
}) => {
  const sliderRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const el = sliderRef.current;
    if (!el) return;
    el.style.setProperty('--attr-min', '0');
    el.style.setProperty('--attr-max', '120');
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
        title="Restart flame progression from T+0m"
        aria-label="Restart flame progression"
      >
        <RotateCcw size={14} />
      </MagneticButton>

      <div className="timeline-slider-wrap">
        <input
          ref={sliderRef}
          id="timeline-scrubber"
          type="range"
          min={0}
          max={120}
          step={3}
          value={currentMinute}
          aria-label="Simulation time in minutes"
          aria-valuetext={`T plus ${currentMinute} minutes`}
          onChange={(e) => onChangeMinute(Number(e.target.value))}
        />
        <div className="timeline-ticks">
          <span>T+0m</span>
          <span>T+30m</span>
          <span>T+60m</span>
          <span>T+90m</span>
          <span>T+120m</span>
        </div>
      </div>

      <div className="timeline-clock">
        <span className="clock-label">PROJECTION</span>
        <strong>T+{currentMinute}m</strong>
      </div>
    </div>
  );
};
