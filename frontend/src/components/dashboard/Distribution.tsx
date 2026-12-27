import {ResponsiveContainer, PieChart, Pie, Cell, Tooltip} from 'recharts';
import Panel from '../ui/Panel';
export interface Slice {name:string; value:number; color:string}
export default function Distribution({title,data}:{title:string;data:Slice[]}) {
 const total=data.reduce((sum,item)=>sum+item.value,0);
 return <Panel><h3>{title}</h3><div className="oa-chart-layout"><div className="oa-chart" aria-hidden="true">{total>0?<ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={data} dataKey="value" nameKey="name" innerRadius="58%" outerRadius="86%" isAnimationActive={false}>{data.map(item=><Cell key={item.name} fill={item.color}/>)}</Pie><Tooltip/></PieChart></ResponsiveContainer>:<div className="oa-zero-ring">0</div>}</div><ul className="oa-legend">{data.map(item=><li key={item.name}><span className="oa-dot" style={{background:item.color}}/><span>{item.name}</span><strong>{item.value}</strong></li>)}</ul></div></Panel>;
}
