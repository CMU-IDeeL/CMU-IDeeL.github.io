import { withBase } from "./url";

export interface NavItem {
  label: string;
  target?: string;
  href?: string;
}

export interface SemesterLink {
  label: string;
  href: string;
  current?: boolean;
}

export const NAV_ITEMS: NavItem[] = [
  { label: "About", target: "#title" },
  { label: "Events", target: "#events" },
  { label: "OH", target: "#oh" },
  { label: "Syllabus", target: "#syllabus" },
  { label: "Lectures", target: "#lectures" },
  { label: "Recitations & Bootcamps", target: "#recitations" },
  { label: "Assignments", target: "#homework" },
  { label: "Projects Page", href: "/shared/project.html" },
];

export const SEMESTER_LINKS: SemesterLink[] = [
  { label: "S27", href: withBase(""), current: true },
  { label: "F26", href: "/F26/" },
  { label: "S26", href: "/S26/" },
];
