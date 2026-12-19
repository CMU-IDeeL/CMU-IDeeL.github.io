import fs from "node:fs";
import path from "node:path";
import { load as parseYaml } from "js-yaml";
import { z } from "zod";

const OptStr = z.unknown().transform((v) => {
  if (v == null) return "";
  if (
    typeof v === "string" ||
    typeof v === "number" ||
    typeof v === "boolean"
  ) {
    return String(v);
  }
  if (typeof v === "object" && "text" in v) {
    return String((v as { text: unknown }).text ?? "");
  }
  return JSON.stringify(v);
});

const LinkItemSchema = z.object({
  text: OptStr,
  url: OptStr,
});

const TopicItemSchema = z.union([
  z.string(),
  z.object({
    main: OptStr,
    sub_topics: z.array(OptStr).default([]),
  }),
]);

export type TopicItem = z.infer<typeof TopicItemSchema>;

const LectureSchema = z.object({
  number: z.number(),
  date: OptStr,
  topics: z.array(TopicItemSchema).default([]),
  slides_videos: z.array(LinkItemSchema).default([]),
  additional_materials: z.array(LinkItemSchema).default([]),
  quiz: z
    .object({
      text: OptStr,
      rowspan: z.number().default(1),
      url: OptStr,
    })
    .optional(),
});

const LecturesFileSchema = z.object({
  lectures: z.array(LectureSchema),
});

const RecitationTopicSchema = z.object({
  id: z.string(),
  title: z.string(),
  materials: z.array(LinkItemSchema).default([]),
  videos: z.array(LinkItemSchema).default([]),
  authors: z.string().default(""),
});

const RecitationGroupSchema = z.object({
  name: z.string(),
  topics: z.array(RecitationTopicSchema).default([]),
});

const RecitationsFileSchema = z.object({
  recitations_0: z
    .array(
      z.object({
        date: z.string().default(""),
        groups: z.array(RecitationGroupSchema).default([]),
      }),
    )
    .default([]),
});

const AssignmentSchema = z.object({
  name: z.string(),
  due_date: z.string().optional().default(""),
  due_date_rowspan: z.number().optional(),
  materials: z.array(LinkItemSchema).default([]),
});

const AssignmentsFileSchema = z.object({
  assignment_groups: z
    .array(
      z.object({
        release_date: z.string().default(""),
        assignments: z.array(AssignmentSchema).default([]),
      }),
    )
    .default([]),
});

function loadYaml<T>(filename: string, schema: z.ZodType<T>): T {
  const filePath = path.resolve(process.cwd(), "src", "data", filename);
  const raw = fs.readFileSync(filePath, "utf-8");
  const parsed = parseYaml(raw);
  return schema.parse(parsed);
}

export function getLectures() {
  return loadYaml("lectures.yaml", LecturesFileSchema).lectures;
}

export function getRecitations() {
  return loadYaml("recitations.yaml", RecitationsFileSchema).recitations_0;
}

export function getAssignmentGroups() {
  return loadYaml("assignments.yaml", AssignmentsFileSchema).assignment_groups;
}

const StaffMemberSchema = z.object({
  name: z.string(),
  email: z.string().optional(),
});

const StaffFileSchema = z.object({
  instructors: z.array(StaffMemberSchema).default([]),
  shadow_instructors: z.array(StaffMemberSchema).default([]),
  head_tas: z.array(StaffMemberSchema).default([]),
  core_tas: z.array(StaffMemberSchema).default([]),
});

export function getStaff() {
  return loadYaml("staff.yaml", StaffFileSchema);
}

const TextbookSchema = z.object({
  title: z.string(),
  url: z.string(),
  image: z.string(),
  authors: z.array(z.string()).default([]),
  edition: z.union([z.string(), z.number()]).transform(String).optional(),
});

const TextbooksFileSchema = z.object({
  textbooks: z.array(TextbookSchema).default([]),
});

export function getTextbooks() {
  return loadYaml("textbooks.yaml", TextbooksFileSchema).textbooks;
}
