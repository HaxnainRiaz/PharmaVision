import { describe, expect, it } from 'vitest';
import { formatSeconds } from './api';

describe('formatSeconds', () => {
  it('returns em-dash for null/undefined', () => {
    expect(formatSeconds(null)).toBe('—');
    expect(formatSeconds(undefined)).toBe('—');
  });

  it('formats short seconds cleanly', () => {
    expect(formatSeconds(12.34)).toBe('12.3s');
  });

  it('formats minutes and seconds cleanly', () => {
    expect(formatSeconds(125)).toBe('2m 5s');
  });
});
