# Round2 LLM Annotation Context

Use this context before assigning any label. The LLM output is only a draft; human review is required before a row becomes gold.

## Annotation Unit

- One row is one student comment.
- `post_text` is context only.
- `comment_text` / `text_clean` is the main annotation target.
- Use post context to understand short or dependent comments, but do not label aspect terms from the post.
- Choose exactly **one dominant aspect category** and exactly **one sentiment**.
- This is not multi-aspect labeling.
- However, the selected dominant aspect may have **multiple aspect terms** in the same comment if they refer to the same selected aspect and sentiment.
- The dataset scope is not UEH-only. Comments from other universities are valid if they are still in a student/university context and have a clear aspect, sentiment, and aspect term.

## Valid Aspect Labels

| Code | Meaning | Include | Exclude |
|---|---|---|---|
| `EDU-PROG` | Chương trình đào tạo | môn học, học phần, chương trình, giáo trình, bài tập, đề thi, độ khó, nội dung học, phương pháp giảng dạy | giảng viên cụ thể, học phí, cơ sở vật chất, việc làm |
| `SUP-SERV` | Dịch vụ hỗ trợ | phòng đào tạo, học vụ, đăng ký môn, giấy tờ, thủ tục, portal, hệ thống hỗ trợ, quy trình xử lý | con người cụ thể, phòng học/wifi/máy lạnh, nội dung môn |
| `STAFF` | Nhân sự | thầy, cô, giảng viên, trợ giảng, nhân viên, cố vấn, thái độ/cách làm việc của người cụ thể | quy trình/phòng ban, môn học, cơ sở vật chất |
| `FACILITIES` | Cơ sở vật chất | phòng học, wifi, máy lạnh, thang máy, thư viện, căn tin, nhà xe, KTX, bàn ghế, máy chiếu | thủ tục, con người, học phí |
| `FIN-STU` | Tài chính sinh viên | học phí, học bổng, lệ phí, chi phí, tiền, miễn giảm, hoàn tiền, hỗ trợ tài chính | chất lượng môn học, thủ tục, hạ tầng |
| `STU-QUAL` | Chất lượng sinh viên | ý thức sinh viên, thái độ học tập, teamwork, học nhóm, kỹ năng, hành vi/năng lực của sinh viên | giảng viên, chính sách, nội dung học phần |
| `CAREER` | Cơ hội nghề nghiệp | thực tập, việc làm, tuyển dụng, CV, job fair, doanh nghiệp, đầu ra nghề nghiệp | môn học, CLB, nghiên cứu học thuật thuần túy |
| `EXTRA` | Hoạt động ngoại khóa | CLB, sự kiện, workshop, cuộc thi, tình nguyện, phong trào, giao lưu | học chính khóa, nghiên cứu, việc làm |
| `RES-QUAL` | Chất lượng nghiên cứu | NCKH, đề tài, paper, seminar học thuật, mentor nghiên cứu, khóa luận, luận văn | môn học thông thường, CLB giải trí, thực tập |
| `OTHER` | Khác trong ngữ cảnh sinh viên/trường | nội dung vẫn liên quan đến sinh viên, đời sống trường, group/cộng đồng sinh viên, góp ý chung về trường, nhưng không map hợp lý vào 9 aspect cụ thể | spam, rao vặt/cá nhân ngoài ngữ cảnh trường, hoặc bất kỳ case nào có thể map hợp lý sang 9 aspect trên |

## Valid Sentiment Labels

- `PS`: positive, khen, hài lòng, đồng tình, thấy ổn/tốt/hợp lý.
- `NG`: negative, chê, than phiền, khó chịu, thất vọng, bất tiện, mỉa mai tiêu cực.
- `NT`: neutral, hỏi đáp, mô tả khách quan, thông tin không có thái độ rõ, hoặc mixed sentiment cân bằng thật sự.

Avoid overusing `OTHER` and `NT`. Use them only when justified by the text.

## Dominant Aspect Rule

If a comment mentions multiple aspects, choose only one dominant aspect by priority:

1. Aspect with the clearest/strongest sentiment.
2. Aspect that is the main topic of the comment.
3. Aspect that causes the attitude.
4. If still tied, choose the aspect appearing earlier.

## Aspect Term Rule

- Return aspect terms as token spans from the provided `comment_indexed_tokens`.
- `post_indexed_tokens` is context only and must not be used for aspect term spans.
- Each term must be the shortest meaningful span representing the selected aspect.
- Aspect terms must appear in the comment tokens; do not invent terms.
- Multiple terms are allowed only when they belong to the same selected dominant aspect.
- If no reasonable term exists, set `keep_drop = REVIEW` or `DROP`.
- Prefer noun phrases, not full clauses.
- Do not select long action phrases as aspect terms.
- For `STAFF`, choose the person/role/name only, e.g. "Thầy Hùng", "thầy", "cô", "giảng viên", "nhân viên"; do not select the whole sentence describing what the teacher does.

## Important Confusions

- `STAFF` vs `SUP-SERV`: person-specific = `STAFF`; system/process/office = `SUP-SERV`.
- `EDU-PROG` vs `STAFF`: course/content/assignment/exam in general = `EDU-PROG`; teacher/instructor behavior, grading style, attendance style, classroom interaction, teaching habit, or experience with a named teacher = `STAFF`.
- `EDU-PROG` vs `CAREER`: learning content = `EDU-PROG`; job/internship/outcome = `CAREER`.
- `FACILITIES` vs `SUP-SERV`: tangible infrastructure = `FACILITIES`; request/repair/process = `SUP-SERV`.
- `FIN-STU` vs `EDU-PROG`: money/fees/scholarships = `FIN-STU`; course quality/difficulty = `EDU-PROG`.
- `RES-QUAL` vs `EDU-PROG`: research/paper/thesis/seminar = `RES-QUAL`; normal course/studying = `EDU-PROG`.

## DROP / REVIEW

Use `DROP` if the comment is spam, ad, off-topic outside the student/university context, too short, unreadable, or impossible to assign aspect/sentiment.

Use `REVIEW` if the comment may be useful but is ambiguous, depends heavily on post context, has multiple competing aspects, or has uncertain term span.

Do not `DROP` just because the sentiment is neutral. If the aspect is clear and sentiment is neutral, use `KEEP` + `NT`.

Do not `DROP` a comment only because it does not fit the nine specific aspects. If it is still about students, campus life, student communities, school-related discussion, or general comments about the university, keep it as `OTHER` with a short term such as "trường", "sinh viên", "UEH", "group", or the closest explicit school-related phrase.

Do not mark a row as `REVIEW` only because it mentions a university other than UEH. If the row is still about student/university life and the aspect/sentiment/span are clear, use `KEEP`.

## Teacher-Specific Override

If the comment is mainly about a specific teacher/instructor/person, choose `STAFF` even when it also mentions assignments, attendance, scores, LMS, exams, or homework.

Examples:

- "Thầy Hùng không điểm danh, cho bài kiểm tra trên LMS, hỏi bài giữa giờ" -> `STAFF`
- "Học thầy này thoải mái, làm theo yêu cầu là điểm cao" -> `STAFF`
- "Cô chấm gắt nhưng dạy dễ hiểu" -> `STAFF`

Only choose `EDU-PROG` if the comment evaluates the course/program/content itself, not the behavior or style of a specific teacher.

## User-Reviewed Correction Rules

These rules come from human review and should override weaker heuristics:

- `sv5t`, "sinh viên 5 tốt", "điểm rèn luyện", "hđ kiếm điểm rèn luyện", CLB/CTV programs, Đoàn/Hội activities -> `EXTRA`.
- If a post looks like product promotion but explicitly says it is a project for a course/môn học, keep it and label `EDU-PROG`.
- Questions about điểm ngành, ngành học, xét tuyển score, thi, or course admission information -> usually `EDU-PROG`, not DROP.
- General facilities/locations/trụ sở/địa điểm connected to institutional context -> `FACILITIES` unless it is clearly a job post.
- English certificates or student output qualification such as Aptis/VSTEP can be `STU-QUAL` when the focus is student qualification/standard, not a course review.
- Short generic requests like "cho e với", "bạn còn cần hem", or vague buying/selling unrelated to school should be `DROP`.
- Generic thanks/greetings/holiday wishes to admin or another user without a school-related evaluative target should be `DROP`, not `OTHER/PS`.
- Internship graduation, company stamp/dấu mộc for internship, and thesis/khóa luận tied to a study module should be `EDU-PROG`.
- External centers/classes/courses not part of the formal university program can be `EXTRA` when discussed as outside learning activity.
- School-related systems/software/platforms such as portal, MultiGo, Turnitin, screenshots/evidence on a system -> `FACILITIES` unless the focus is an administrative process handled by a department.
- `học vụ`, asking an office/department, registration support, absence email/process -> `SUP-SERV`.
- Housing/rental/trọ/KTX private search is `OTHER` unless it is clearly an official university facility.
- Name-tag-only comments or vague "tư vấn giúp" without a clear target should be `DROP` or `REVIEW`, not `STAFF`.
- Short standalone names of majors/courses such as "Quản trị thương hiệu" can be `EDU-PROG` if they clearly refer to an academic program/course.
- Student language skills or ability such as "nghe nói gần như con số 0" -> `STU-QUAL` when the focus is student capability.
- TOEIC/certificate submission, score conversion, deadline extension, or document-processing questions -> `SUP-SERV`.
- External learning centers/academies such as TPP Academy or a private center -> `EXTRA`.
- Artists, concerts, performances, campus entertainment, or named performers such as HT2/HIEUTHUHAI/hurrykng -> `EXTRA`.
- Campus commuting/routes to a university facility such as "csN", "cơ sở N", "bãi xe", "nhà xe", "cơ sở B" -> `FACILITIES`.
- Private housing/trọ, nearby convenience stores/parks, or room rental amenities outside the university -> `DROP` or `OTHER`, not `FACILITIES`.
- Pass books/materials with listed course names can be `EDU-PROG` if the terms are actual subjects.
- Student jobs, internships, part-time work, tutoring as work, job fees, "job", "intern", "tuyển dụng" -> `CAREER`.
- Scholarship/fees/payments/cash preparation/change money/tuition debt -> `FIN-STU`.
- Opening a class, registration to retake a course, uploading files, evidence/minh chứng, certificate submission/exemption process -> `SUP-SERV`, unless the main issue is platform failure (`FACILITIES`).
- Faculty/department names such as "Khoa Tài chính" can be `SUP-SERV` when referring to an administrative unit.
- If text is only a fragment like "Gần bhx", "K21 có á", or unrelated pass/sales outside school context -> `DROP`.
- Club/campus activity timing/location questions should be `EXTRA` if they refer to student events.
- MOS, Word, Excel, PowerPoint skills, and self-study for certificates can be `STU-QUAL` when the focus is student capability.
- Course materials, exam questions/answers, and subject documents for normal classes -> `EDU-PROG`, not `RES-QUAL`.
- Surveys conducted for student research, NCKH/KLTN support, research guides, and thesis/research materials -> `RES-QUAL`.
- Graduation review/xét tốt nghiệp, graduation rewards, certificates/benefits related to graduation administration -> `SUP-SERV`.
- `OTHER` is for residual but still in-scope school/student context. Examples: vague school/community comments, general student-life discussion, comments about a school group/confession, or school-related remarks that cannot be mapped to EDU-PROG/SUP-SERV/STAFF/FACILITIES/FIN-STU/STU-QUAL/CAREER/EXTRA/RES-QUAL.
- Do not treat `OTHER` as trash. Trash/spam/university-unrelated ads are `DROP`; school-related residual comments are `OTHER`.
