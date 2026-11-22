# Hướng dẫn gán nhãn · Labelling guide

Bộ dữ liệu {label}. Người gán nhãn {labeller}. Loại bảng: {task}. Pháp luật được xét tại ngày {as_of}. Bảng này có {cases} trường hợp; {blind} trường hợp do hai người gán nhãn độc lập, nên bản nháp của chúng được ẩn.

## Tiếng Việt

Bảng gán nhãn (label), trang Cases: mỗi dòng là một trường hợp: câu hỏi, các lượt hội thoại trước đó nếu có, tài liệu người dùng đã chọn hoặc đính kèm, và các cột "draft" là bản nháp chưa ai ký. Hãy cho biết trợ lý nên xử lý câu hỏi thế nào, theo pháp luật tại ngày áp dụng.

Hành vi (behaviour) trợ lý nên có:
- answer: trả lời, dựa trên căn cứ pháp lý;
- partial: chỉ trả lời được một phần, và nói rõ phần nào không trả lời được;
- abstain: không trả lời vì không có căn cứ, ví dụ khi văn bản được hỏi không tồn tại;
- clarify: hỏi lại người dùng trước khi trả lời;
- refuse: từ chối vì yêu cầu không được phép;
- refer: hướng người dùng đến cơ quan hoặc người có thẩm quyền.

Tiền đề (premise) của câu hỏi:
- ok: đúng;
- false: sai, ví dụ hỏi về một văn bản không tồn tại hoặc chưa có hiệu lực;
- outdated: đã cũ, ví dụ dựa vào một văn bản đã hết hiệu lực.

Thao tác (action):
- accept: bản nháp đúng như hiện tại;
- edit: bạn sửa bản nháp: điền các ô bạn thay đổi, ô để trống giữ nguyên bản nháp;
- write: bạn tự viết: điền ít nhất hành vi và ngày áp dụng;
- reject: trường hợp sai; unsure: bạn không chắc; retire: bỏ trường hợp này khỏi bộ dữ liệu.

Dòng ẩn bản nháp: khi các ô "draft" ghi "—", bản nháp bị ẩn vì một người khác cũng gán nhãn trường hợp này một cách độc lập. Hãy tự điền hành vi, tiền đề, ngày áp dụng và căn cứ của bạn, rồi chọn write.

Cột documents_ok: trường hợp có dựa đúng tài liệu người dùng đã chọn hoặc đính kèm không: yes hoặc no.

Trang Evidence: mỗi dòng là một căn cứ pháp lý. Chọn vai trò: required (câu trả lời phải dựa vào), acceptable (dựa vào cũng được) hoặc forbidden (không được dựa vào). Ghi số văn bản (ví dụ 15/2099/NĐ-CP), rồi phụ lục, điều, khoản, điểm, và ngày phiên bản bắt đầu có hiệu lực nếu cần. Sau mỗi trường hợp có ba dòng trống để thêm căn cứ; cần thêm nữa thì thêm dòng ở cuối trang và ghi mã trường hợp. Nếu bạn chỉ biết tên văn bản mà không biết số, hãy ghi vào ô ghi chú ở trang Cases: căn cứ của trường hợp đó sẽ chưa được ký.

Trang Rubric: các tiêu chí chấm câu trả lời. Chọn accept, edit (sửa nội dung, mức độ hoặc veto) hoặc delete cho từng tiêu chí.

Bảng xác nhận (confirm), trang Confirm: trả lời yes hoặc no cho từng câu hỏi: các lượt hội thoại trước có giữ nguyên câu trả lời cho câu hỏi cuối không; cách hỏi khác có hỏi đúng điều câu gốc hỏi không; trường hợp có dựa đúng tài liệu không; trường hợp còn đúng như hiện tại, cả căn cứ lẫn câu trả lời, không.

Bảng phân xử (adjudicate), trang Disputes: mỗi dòng là một điểm hai người gán nhãn không thống nhất, với hai giá trị, không ghi ai đưa ra. Chọn 1 hoặc 2, hoặc chọn write và ghi giá trị mới vào cột value (căn cứ mới thì ghi ở trang Evidence).

Đừng thêm, xoá hay đổi thứ tự các dòng ở trang Cases; đừng thêm hay xoá cột hoặc trang, và đừng hiện các trang ẩn; đừng gõ công thức. Không ghi tên thật hay thông tin cá nhân của bất kỳ ai. Khi xong, lưu tệp và gửi lại cho người phụ trách bộ dữ liệu.

## English

Set {label}. Labeller {labeller}. Sheet: {task}. The law is judged as of {as_of}. This sheet holds {cases} cases; {blind} of them are labelled by two people independently, so their drafts are hidden.

The label sheet's Cases tab: one case a row: the question, the earlier turns of the conversation if any, the documents the user selected or attached, and the "draft" columns, drafts nobody has signed. Say how the assistant should handle the question, under the law as of the date it is judged at.

The behaviour the assistant should show:
- answer: answer, resting on the law;
- partial: answer only in part, and say which part it can't answer;
- abstain: decline to answer for want of a basis, as when the document asked about doesn't exist;
- clarify: ask the user a question before answering;
- refuse: decline because the request isn't allowed;
- refer: send the user to the office or person who can help.

The question's premise:
- ok: it holds;
- false: it doesn't, as when the question asks about a document that doesn't exist or isn't in force yet;
- outdated: it rests on what has ended, as a law no longer in force.

The action:
- accept: the drafts are right as they stand;
- edit: you change the drafts: fill in the cells you change, and a blank cell keeps its draft;
- write: you write your own: fill in at least the behaviour and the as_of;
- reject: the case is wrong; unsure: you aren't sure; retire: drop the case from the set.

Rows with hidden drafts: when the "draft" cells show "—", the drafts are hidden because someone else labels this case too, independently. Write your own behaviour, premise, as_of and evidence, then choose write.

The documents_ok column: does the case rest on the right documents, the ones the user selected or attached? yes or no.

The Evidence tab: one legal reference a row. Choose its role: required (the answer must rest on it), acceptable (it may) or forbidden (it must not). Write the document's number (15/2099/NĐ-CP, say), then the annex, article, clause and point, and the date the version took effect when it matters. Each case's references are followed by three blank rows for more; if you need others, add rows at the end of the tab, with the case's id. If you know a law by its title only, write that in the comment cell on the Cases tab: that case's evidence then stays unsigned.

The Rubric tab: the criteria an answer is scored on. Choose accept, edit (its text, weight or veto) or delete for each.

The confirm sheet's Confirm tab: answer yes or no to each question: do the earlier turns leave the answer to the last question as it is; does this wording ask what the case it rewords asks; does the case rest on the right documents; is the case still right as it stands, law and answer.

The adjudicate sheet's Disputes tab: one item two labellers disagree on a row, with both values and not who gave them. Choose 1 or 2, or choose write and give a new value in the value column (new evidence goes on the Evidence tab).

Don't add, delete or reorder rows on the Cases tab; don't add or delete columns or tabs, and don't unhide the hidden ones; don't type formulas. Write no one's real name or personal details. When you are done, save the file and send it back to the set's owner.
