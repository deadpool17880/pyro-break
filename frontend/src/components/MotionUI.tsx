import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Check, Search, X } from 'lucide-react';

const prefersReducedMotion = () =>
  typeof window !== 'undefined' &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/* 1. Tab Pill Glide */
export interface TabPillItem<T extends string> {
  id: T;
  label: React.ReactNode;
  title?: string;
}

interface TabPillGlideProps<T extends string> {
  items: TabPillItem<T>[];
  value: T;
  onChange: (value: T) => void;
  className?: string;
  pillClassName?: string;
  btnClassName?: string;
  ariaLabel?: string;
  role?: 'tablist' | 'group';
}

export function TabPillGlide<T extends string>({
  items,
  value,
  onChange,
  className = 'pill-glide-bar',
  pillClassName = 'pill-glide-indicator',
  btnClassName = 'pill-glide-btn',
  ariaLabel,
  role = 'group',
}: TabPillGlideProps<T>) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const btnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [indicator, setIndicator] = useState<{ left: number; top: number; width: number; height: number; ready: boolean }>({
    left: 0,
    top: 0,
    width: 0,
    height: 0,
    ready: false,
  });

  const measure = () => {
    const activeEl = btnRefs.current[value];
    if (!activeEl) return;
    setIndicator({
      left: activeEl.offsetLeft,
      top: activeEl.offsetTop,
      width: activeEl.offsetWidth,
      height: activeEl.offsetHeight,
      ready: true,
    });
  };

  useLayoutEffect(() => {
    measure();
  }, [value, items.length]);

  useEffect(() => {
    if (!containerRef.current) return;
    const ro = new ResizeObserver(measure);
    ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, [value]);

  return (
    <div ref={containerRef} className={`motion-pill-bar ${className}`} role={role} aria-label={ariaLabel}>
      {indicator.ready && (
        <div
          className={`motion-pill-indicator ${pillClassName}`}
          aria-hidden="true"
          style={{
            width: `${indicator.width}px`,
            height: `${indicator.height}px`,
            transform: `translate3d(${indicator.left}px, ${indicator.top}px, 0)`,
          }}
        />
      )}
      {items.map((item) => {
        const active = item.id === value;
        return (
          <button
            key={item.id}
            ref={(el) => {
              btnRefs.current[item.id] = el;
            }}
            type="button"
            role={role === 'tablist' ? 'tab' : undefined}
            aria-selected={role === 'tablist' ? active : undefined}
            aria-pressed={role === 'group' ? active : undefined}
            title={item.title}
            className={`motion-pill-btn ${btnClassName} ${active ? 'active' : ''}`}
            onClick={() => onChange(item.id)}
          >
            {item.label}
          </button>
        );
      })}
    </div>
  );
}

/* 2. Toggle Squash */
interface ToggleSquashProps {
  checked: boolean;
  onChange: () => void;
  label: string;
  className?: string;
}

export const ToggleSquash: React.FC<ToggleSquashProps> = ({ checked, onChange, label, className = '' }) => (
  <label className={`motion-squash-row ${className}`}>
    <input type="checkbox" checked={checked} onChange={onChange} className="motion-squash-input" />
    <span className="motion-squash-track" aria-hidden="true">
      <span className="motion-squash-thumb" />
    </span>
    <span className="motion-squash-label">{label}</span>
  </label>
);

/* 3. Hold to Confirm */
interface HoldConfirmButtonProps {
  onConfirm: () => void | Promise<void>;
  children: React.ReactNode;
  holdMs?: number;
  className?: string;
  title?: string;
  disabled?: boolean;
}

export const HoldConfirmButton: React.FC<HoldConfirmButtonProps> = ({
  onConfirm,
  children,
  holdMs = 620,
  className = '',
  title,
  disabled = false,
}) => {
  const [holding, setHolding] = useState(false);
  const [nudge, setNudge] = useState(false);
  const [progress, setProgress] = useState(0);
  const [done, setDone] = useState(false);
  const rafRef = useRef(0);
  const startRef = useRef(0);
  const wasHoldingRef = useRef(false);

  const stop = (fromPointerRelease = false) => {
    cancelAnimationFrame(rafRef.current);
    const elapsed = performance.now() - startRef.current;
    setHolding(false);
    setProgress(0);
    if (fromPointerRelease && wasHoldingRef.current && elapsed > 20 && elapsed < holdMs) {
      setNudge(true);
      window.setTimeout(() => setNudge(false), 680);
    }
    wasHoldingRef.current = false;
  };

  const begin = (e: React.SyntheticEvent) => {
    if (disabled) return;
    if ('button' in e && (e as React.PointerEvent).button !== 0) return;
    wasHoldingRef.current = true;
    setNudge(false);
    setHolding(true);
    setDone(false);
    startRef.current = performance.now();
    const step = (now: number) => {
      const p = Math.min(1, (now - startRef.current) / holdMs);
      setProgress(p);
      if (p >= 1) {
        stop(false);
        setDone(true);
        Promise.resolve(onConfirm()).finally(() => {
          window.setTimeout(() => setDone(false), 850);
        });
      } else {
        rafRef.current = requestAnimationFrame(step);
      }
    };
    rafRef.current = requestAnimationFrame(step);
  };

  useEffect(() => () => cancelAnimationFrame(rafRef.current), []);

  return (
    <button
      type="button"
      disabled={disabled}
      title={title}
      className={`motion-hold-btn ${className} ${holding ? 'is-holding' : ''} ${nudge ? 'hold-nudge' : ''} ${done ? 'is-done' : ''}`}
      onPointerDown={begin}
      onPointerUp={() => stop(true)}
      onPointerLeave={() => stop(false)}
      onPointerCancel={() => stop(false)}
      onKeyDown={(e) => {
        if ((e.key === 'Enter' || e.key === ' ') && !e.repeat) {
          e.preventDefault();
          begin(e);
        }
      }}
      onKeyUp={(e) => {
        if (e.key === 'Enter' || e.key === ' ') stop(true);
      }}
    >
      <span className="motion-hold-fill" style={{ transform: `scaleX(${progress})` }} aria-hidden="true" />
      <span className="motion-btn-inner">{done ? 'Confirmed ✓' : nudge ? 'Hold 0.6s ↓' : holding ? 'Holding…' : children}</span>
    </button>
  );
};

/* 4. Magnetic Button */
interface MagneticButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  strength?: number;
}

export const MagneticButton: React.FC<MagneticButtonProps> = ({
  children,
  className = '',
  strength = 4,
  style,
  ...rest
}) => {
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const reduce = prefersReducedMotion();

  return (
    <button
      {...rest}
      className={`motion-magnetic-btn ${className}`}
      style={{
        ...style,
        transform: offset.x || offset.y ? `translate3d(${offset.x}px, ${offset.y}px, 0)` : undefined,
      }}
      onPointerMove={(e) => {
        if (!reduce && !rest.disabled) {
          const r = e.currentTarget.getBoundingClientRect();
          const x = ((e.clientX - (r.left + r.width / 2)) / Math.max(1, r.width / 2)) * strength;
          const y = ((e.clientY - (r.top + r.height / 2)) / Math.max(1, r.height / 2)) * (strength * 0.75);
          setOffset({ x: Number(x.toFixed(2)), y: Number(y.toFixed(2)) });
        }
        rest.onPointerMove?.(e);
      }}
      onPointerLeave={(e) => {
        setOffset({ x: 0, y: 0 });
        rest.onPointerLeave?.(e);
      }}
    >
      {children}
    </button>
  );
};

/* 5. Button to Progress */
interface ProgressButtonProps {
  onClick: () => void | Promise<void>;
  busy?: boolean;
  busyLabel?: string;
  doneLabel?: string;
  className?: string;
  title?: string;
  children: React.ReactNode;
}

export const ProgressButton: React.FC<ProgressButtonProps> = ({
  onClick,
  busy: controlledBusy,
  busyLabel = 'Working…',
  doneLabel = 'Done',
  className = '',
  title,
  children,
}) => {
  const [internalBusy, setInternalBusy] = useState(false);
  const [done, setDone] = useState(false);
  const busy = controlledBusy ?? internalBusy;

  const handleClick = async () => {
    if (busy) return;
    const t0 = performance.now();
    setInternalBusy(true);
    setDone(false);
    try {
      await Promise.resolve(onClick());
      const waitMore = Math.max(0, 280 - (performance.now() - t0));
      if (waitMore > 0) await new Promise((r) => setTimeout(r, waitMore));
      setDone(true);
      window.setTimeout(() => setDone(false), 850);
    } finally {
      setInternalBusy(false);
    }
  };

  return (
    <MagneticButton
      type="button"
      disabled={busy}
      title={title}
      onClick={handleClick}
      className={`motion-progress-btn ${className} ${busy ? 'is-busy' : ''} ${done ? 'is-done' : ''}`}
    >
      <span className="motion-btn-inner">
        {done ? (
          <>
            <Check size={12} aria-hidden="true" />
            <span>{doneLabel}</span>
          </>
        ) : busy ? (
          <span>{busyLabel}</span>
        ) : (
          children
        )}
      </span>
    </MagneticButton>
  );
};

/* 6. Origin-Aware Menu */
interface OriginMenuProps {
  triggerLabel: React.ReactNode;
  triggerClassName?: string;
  menuClassName?: string;
  align?: 'left' | 'right';
  children: (close: () => void) => React.ReactNode;
}

export const OriginMenu: React.FC<OriginMenuProps> = ({
  triggerLabel,
  triggerClassName = 'hud-chip',
  menuClassName = '',
  align = 'right',
  children,
}) => {
  const [open, setOpen] = useState(false);
  const [origin, setOrigin] = useState('top right');
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const btnRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDocClick);
    window.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocClick);
      window.removeEventListener('keydown', onKey);
    };
  }, []);

  const toggle = () => {
    const next = !open;
    if (next && btnRef.current && menuRef.current) {
      const tr = btnRef.current.getBoundingClientRect();
      const mr = menuRef.current.getBoundingClientRect();
      setOrigin(`${tr.left + tr.width / 2 - mr.left}px ${tr.top + tr.height / 2 - mr.top}px`);
    }
    setOpen(next);
  };

  return (
    <div ref={wrapRef} className="motion-origin-anchor">
      <button
        ref={btnRef}
        type="button"
        aria-expanded={open}
        className={triggerClassName}
        onClick={toggle}
      >
        {triggerLabel}
      </button>
      <div
        ref={menuRef}
        className={`motion-origin-menu ${align === 'left' ? 'align-left' : 'align-right'} ${open ? 'is-open' : ''} ${menuClassName}`}
        style={{ transformOrigin: origin }}
      >
        {children(() => setOpen(false))}
      </div>
    </div>
  );
};

/* 7. Search Expand */
export interface SearchItemOption {
  id: string;
  label: string;
  kind: string;
  lat: number;
  lon: number;
  zoom?: number;
}

interface ExpandSearchProps {
  items: SearchItemOption[];
  placeholder?: string;
  onSelect: (item: SearchItemOption) => void;
  onCoordsSubmit?: (lat: number, lon: number) => void;
}

export const ExpandSearch: React.FC<ExpandSearchProps> = ({
  items,
  placeholder = 'Find sector, reserve, peak or lat, lon…',
  onSelect,
  onCoordsSubmit,
}) => {
  const [expanded, setExpanded] = useState(false);
  const [query, setQuery] = useState('');
  const [activeIdx, setActiveIdx] = useState(0);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const trimmed = query.trim();
  const coordMatch = trimmed.match(/^(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)$/);
  const matches: SearchItemOption[] = React.useMemo(() => {
    if (coordMatch) {
      const lat = Number(coordMatch[1]);
      const lon = Number(coordMatch[2]);
      if (lat >= -82 && lat <= 82 && lon >= -180 && lon <= 180) {
        return [{ id: 'coords', label: `Relocate to ${lat.toFixed(4)}°N, ${lon.toFixed(4)}°E`, kind: 'COORDS', lat, lon, zoom: 13 }];
      }
    }
    if (!trimmed) return items.slice(0, 7);
    const q = trimmed.toLowerCase();
    return items.filter((it) => it.label.toLowerCase().includes(q) || it.kind.toLowerCase().includes(q)).slice(0, 7);
  }, [trimmed, items]);

  useEffect(() => {
    setActiveIdx(0);
  }, [trimmed]);

  useEffect(() => {
    const onDoc = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) setExpanded(false);
    };
    document.addEventListener('mousedown', onDoc);
    return () => document.removeEventListener('mousedown', onDoc);
  }, []);

  const choose = (item: SearchItemOption | undefined) => {
    if (!item) return;
    if (item.id === 'coords' && onCoordsSubmit) onCoordsSubmit(item.lat, item.lon);
    else onSelect(item);
    setQuery('');
    setExpanded(false);
  };

  return (
    <div ref={wrapRef} className={`motion-search-expand ${expanded ? 'expanded' : ''}`}>
      <button
        type="button"
        className="motion-search-trigger"
        aria-expanded={expanded}
        onClick={() => {
          setExpanded((v) => !v);
          window.setTimeout(() => inputRef.current?.focus(), 40);
        }}
        title="Search places, sectors, peaks or lat, lon"
      >
        <Search size={13} aria-hidden="true" />
        {!expanded && <span className="motion-search-label">Find</span>}
      </button>
      <input
        ref={inputRef}
        type="text"
        value={query}
        placeholder={placeholder}
        aria-label={placeholder}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Escape') setExpanded(false);
          else if (e.key === 'ArrowDown') {
            e.preventDefault();
            if (matches.length) setActiveIdx((i) => (i + 1) % matches.length);
          } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            if (matches.length) setActiveIdx((i) => (i - 1 + matches.length) % matches.length);
          } else if (e.key === 'Enter') {
            e.preventDefault();
            choose(matches[activeIdx]);
          }
        }}
      />
      {query && (
        <button type="button" className="motion-search-clear" onClick={() => setQuery('')} aria-label="Clear search">
          <X size={12} />
        </button>
      )}
      {expanded && matches.length > 0 && (
        <div className="motion-search-results" role="listbox">
          {matches.map((m, idx) => (
            <button
              key={m.id}
              type="button"
              role="option"
              aria-selected={idx === activeIdx}
              className={`motion-search-item ${idx === activeIdx ? 'active' : ''}`}
              onClick={() => choose(m)}
            >
              <span>{m.label}</span>
              <span className="motion-search-kind">{m.kind}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
};

/* 8. Skeleton Handoff */
export const SkeletonBlock: React.FC<{ height?: number | string; className?: string }> = ({
  height = 18,
  className = '',
}) => <div className={`motion-skeleton-block ${className}`} style={{ height }} aria-hidden="true" />;

/* 9. Velocity Tilt Card */
interface VelocityTiltCardProps {
  className?: string;
  children: React.ReactNode;
}

export const VelocityTiltCard: React.FC<VelocityTiltCardProps> = ({ className = '', children }) => {
  const cardRef = useRef<HTMLDivElement | null>(null);
  const animRef = useRef({ lastX: 0, lastT: 0, rx: 0, ry: 0, trx: 0, tryy: 0, raf: 0 });
  const reduce = prefersReducedMotion();

  useEffect(() => () => cancelAnimationFrame(animRef.current.raf), []);

  const tick = () => {
    const a = animRef.current;
    const el = cardRef.current;
    if (!el) return;
    a.rx += (a.trx - a.rx) * 0.22;
    a.ry += (a.tryy - a.ry) * 0.22;
    el.style.transform = `perspective(820px) rotateX(${a.rx.toFixed(2)}deg) rotateY(${a.ry.toFixed(2)}deg)`;
    if (Math.abs(a.rx - a.trx) > 0.05 || Math.abs(a.ry - a.tryy) > 0.05) {
      a.raf = requestAnimationFrame(tick);
    } else {
      a.raf = 0;
      if (a.trx === 0 && a.tryy === 0) el.style.transform = '';
    }
  };

  return (
    <div
      ref={cardRef}
      className={`motion-velocity-tilt ${className}`}
      onPointerMove={(e) => {
        if (reduce || !cardRef.current) return;
        const r = cardRef.current.getBoundingClientRect();
        const nx = (e.clientX - r.left) / Math.max(1, r.width) - 0.5;
        const ny = (e.clientY - r.top) / Math.max(1, r.height) - 0.5;
        const now = performance.now();
        const a = animRef.current;
        const vx = a.lastT ? Math.max(-1.4, Math.min(1.4, (e.clientX - a.lastX) / Math.max(8, now - a.lastT))) : 0;
        a.lastX = e.clientX;
        a.lastT = now;
        a.trx = -ny * 5.2;
        a.tryy = nx * 5.8 + vx * 2.0;
        cardRef.current.style.setProperty('--tilt-mx', `${((nx + 0.5) * 100).toFixed(1)}%`);
        cardRef.current.style.setProperty('--tilt-my', `${((ny + 0.5) * 100).toFixed(1)}%`);
        if (!a.raf) a.raf = requestAnimationFrame(tick);
      }}
      onPointerLeave={() => {
        const a = animRef.current;
        a.lastT = 0;
        a.trx = 0;
        a.tryy = 0;
        if (!a.raf) a.raf = requestAnimationFrame(tick);
      }}
    >
      {children}
    </div>
  );
};
